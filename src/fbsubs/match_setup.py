import csv
import io
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .textnorm import normalize
from .config import PROMPT_MAX_CHARS

_NAME_PARTICLES = {"de", "da", "do", "dos", "di", "del", "della", "van", "von", "al", "el", "bin", "ben", "le", "la"}


@dataclass
class Player:
    name: str
    team: str
    number: int | None = None
    position: str = ""
    aliases: list[str] = field(default_factory=list)


@dataclass
class MatchSetup:
    match_id: str
    home_team: str
    away_team: str
    players: list[Player]
    team_aliases: dict[str, list[str]]
    staff: list[str]
    created_at: str = field(compare=False)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> "MatchSetup":
        return MatchSetup(
            match_id=data.get("match_id", ""),
            home_team=data.get("home_team", ""),
            away_team=data.get("away_team", ""),
            players=[Player(**player) for player in data.get("players", [])],
            team_aliases=data.get("team_aliases", {}),
            staff=data.get("staff", []),
            created_at=data.get("created_at", ""),
        )


def _nfc(value):
    return unicodedata.normalize("NFC", value.strip()) if value else ""


def _new_setup(home="", away="", players=None, team_aliases=None, staff=None):
    home_key = normalize(home).replace(" ", "-")
    away_key = normalize(away).replace(" ", "-")
    return MatchSetup(
        match_id=f"{home_key}-vs-{away_key}".strip("-") if home or away else "",
        home_team=_nfc(home),
        away_team=_nfc(away),
        players=players or [],
        team_aliases=team_aliases or {},
        staff=staff or [],
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _builtin_index():
    path = Path(__file__).resolve().parents[2] / "data" / "teams_builtin.json"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def builtin_team_names() -> list[str]:
    return [team["name"] for team in _builtin_index()]


def get_builtin_team(name: str) -> dict | None:
    target = normalize(name)
    for team in _builtin_index():
        if target == normalize(team["name"]) or target in {
            normalize(alias) for alias in team.get("aliases", [])
        }:
            return team
    return None


def _add_builtin_aliases(setup):
    for team_name in (setup.home_team, setup.away_team):
        builtin = get_builtin_team(team_name)
        if builtin:
            aliases = setup.team_aliases.setdefault(team_name, [])
            for alias in builtin.get("aliases", []):
                if alias not in aliases:
                    aliases.append(alias)


def _merge_players(players):
    merged = []
    seen = {}
    for player in players:
        key = (normalize(player.team), normalize(player.name))
        if key in seen:
            existing = merged[seen[key]]
            existing.aliases = list(dict.fromkeys(existing.aliases + player.aliases))
            if existing.number is None:
                existing.number = player.number
            if not existing.position:
                existing.position = player.position
        else:
            seen[key] = len(merged)
            merged.append(player)
    return merged


def _finish(setup, warnings, home=None, away=None):
    setup.home_team = _nfc(home) or setup.home_team
    setup.away_team = _nfc(away) or setup.away_team
    setup.players = _merge_players(setup.players)
    if not setup.home_team and setup.players:
        setup.home_team = setup.players[0].team
    if not setup.away_team:
        teams = list(dict.fromkeys(player.team for player in setup.players))
        if len(teams) > 1:
            setup.away_team = teams[1]
    if not setup.match_id:
        home_key = normalize(setup.home_team).replace(" ", "-")
        away_key = normalize(setup.away_team).replace(" ", "-")
        setup.match_id = f"{home_key}-vs-{away_key}".strip("-")
    _add_builtin_aliases(setup)
    if not setup.home_team and not setup.away_team and not setup.players:
        raise ValueError("No teams or players found in lineup")
    return setup, warnings


def _parse_csv(text):
    warnings = []
    players = []
    reader = csv.DictReader(io.StringIO(text))
    headers = {header.strip().lower() for header in (reader.fieldnames or [])}
    if not {"team", "name"}.issubset(headers):
        return _new_setup(), ["line 1: CSV requires team and name headers"]

    for line_number, row in enumerate(reader, 2):
        values = {key.strip().lower(): _nfc(value or "") for key, value in row.items() if key}
        team, name = values.get("team", ""), values.get("name", "")
        if not team or not name:
            warnings.append(f"line {line_number}: missing team or name")
            continue
        number = None
        if values.get("number"):
            try:
                number = int(values["number"])
            except ValueError:
                warnings.append(f"line {line_number}: could not read number '{values['number']}'")
        aliases = [_nfc(alias) for alias in values.get("aliases", "").split("|") if alias.strip()]
        players.append(Player(name=name, team=team, number=number, position=values.get("position", ""), aliases=aliases))

    teams = list(dict.fromkeys(player.team for player in players))
    return _new_setup(teams[0] if teams else "", teams[1] if len(teams) > 1 else "", players), warnings


def _parse_txt(text):
    warnings = []
    setup = _new_setup()
    current_team = ""
    home_seen = False
    away_seen = False
    team_header_count = 0
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = _nfc(raw_line)
        if not line or line.startswith("#"):
            continue

        match = re.match(r"^(Home|Away)\s*:\s*(.*)$", line, re.IGNORECASE)
        if match:
            label, name = match.group(1).lower(), _nfc(match.group(2))
            current_team = name
            if label == "home":
                setup.home_team, home_seen = name, True
            else:
                setup.away_team, away_seen = name, True
            continue

        match = re.match(r"^(?:Team|Club)\s*:\s*(.+)$", line, re.IGNORECASE)
        if match:
            team_header_count += 1
            current_team = _nfc(match.group(1))
            if not home_seen and not setup.home_team:
                setup.home_team = current_team
            elif not away_seen and not setup.away_team:
                setup.away_team = current_team
            continue

        match = re.match(r"^(?:Referee|Coach)\s*:\s*(.+)$", line, re.IGNORECASE)
        if match:
            setup.staff.append(_nfc(match.group(1)))
            continue

        match = re.match(r"^(?:Team\s+)?Aliases\s*:\s*(.+)$", line, re.IGNORECASE)
        if match and current_team:
            aliases = [_nfc(alias) for alias in match.group(1).split(",") if alias.strip()]
            setup.team_aliases.setdefault(current_team, []).extend(aliases)
            continue

        if not current_team:
            warnings.append(f"line {line_number}: no team block for player")
            continue

        player_line, separator, alias_text = line.partition("|")
        number = None
        number_match = re.match(r"^(\S+)\s+(.+)$", player_line.strip())
        if number_match:
            possible_number, player_line = number_match.groups()
            if possible_number.isdigit():
                number = int(possible_number)
            elif len(possible_number) == 1:
                warnings.append(f"line {line_number}: could not read number '{possible_number}'")
                player_line = f"{possible_number} {player_line}".strip()
            else:
                player_line = f"{possible_number} {player_line}".strip()
        position_match = re.search(r"\(([^()]*)\)\s*$", player_line)
        position = position_match.group(1).strip() if position_match else ""
        if position_match:
            player_line = player_line[:position_match.start()].strip()
        name = _nfc(player_line)
        if not name:
            warnings.append(f"line {line_number}: could not read player name")
            continue
        aliases = [_nfc(alias) for alias in alias_text.split(",") if alias.strip()] if separator else []
        setup.players.append(Player(name=name, team=current_team, number=number, position=position, aliases=aliases))

    if team_header_count and not setup.home_team and not setup.away_team:
        warnings.append("no team names found")
    return setup, warnings


def parse_lineup_text(text: str, home=None, away=None) -> tuple[MatchSetup, list[str]]:
    text = text.lstrip("\ufeff")
    stripped = text.strip()
    if stripped.startswith("{"):
        warnings = []
        try:
            setup = MatchSetup.from_dict(json.loads(stripped))
        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            setup = _new_setup()
            warnings.append(f"invalid JSON lineup: {exc}")
    elif stripped and {"team", "name"}.issubset(
        {header.strip().lower() for header in next(csv.reader([stripped.splitlines()[0]]), [])}
    ):
        setup, warnings = _parse_csv(text)
    else:
        setup, warnings = _parse_txt(text)
    return _finish(setup, warnings, home=home, away=away)


def parse_lineup_file(path: str, home=None, away=None) -> tuple[MatchSetup, list[str]]:
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8-sig")
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        setup, warnings = _parse_csv(text.lstrip("\ufeff"))
        return _finish(setup, warnings, home=home, away=away)
    if suffix == ".json":
        try:
            setup = MatchSetup.from_dict(json.loads(text))
        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid JSON lineup: {exc}") from exc
        return _finish(setup, [], home=home, away=away)
    if suffix == ".txt":
        setup, warnings = _parse_txt(text)
        return _finish(setup, warnings, home=home, away=away)
    return parse_lineup_text(text, home=home, away=away)


def save_match(setup: MatchSetup, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(setup.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_match(path) -> MatchSetup:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Match file not found: {path}")
    with file_path.open(encoding="utf-8") as handle:
        return MatchSetup.from_dict(json.load(handle))


def build_prompt(setup: MatchSetup, lang: str, max_chars=PROMPT_MAX_CHARS) -> str:
    if setup is None:
        return ""
    names = [name for name in (setup.home_team, setup.away_team) if name]
    players = sorted(
        setup.players,
        key=lambda player: (player.number is None or not 1 <= player.number <= 11,
                            player.number if player.number is not None else 1000),
    )
    for player in players:
        parts = player.name.split()
        if not parts:
            continue
        if len(parts) > 1 and parts[-2].lower() in _NAME_PARTICLES:
            names.append(" ".join(parts[-2:]))
        else:
            names.append(parts[-1])
    names.extend(setup.staff)
    prompt = []
    length = 0
    for name in dict.fromkeys(_nfc(value) for value in names if value):
        extra = len(name) + (2 if prompt else 0)
        if length + extra > max_chars:
            break
        prompt.append(name)
        length += extra
    return ", ".join(prompt)


def interactive_setup() -> MatchSetup:
    home = _nfc(input("Home team: "))
    away = _nfc(input("Away team: "))
    print("Enter player lines as: number Name (POS) | alias1, alias2")
    print("Enter a blank line when finished.")
    lines = [f"Home: {home}"]
    while True:
        line = input("Home player: ")
        if not line:
            break
        lines.append(line)
    lines.append(f"Away: {away}")
    while True:
        line = input("Away player: ")
        if not line:
            break
        lines.append(line)
    setup, _ = parse_lineup_text("\n".join(lines))
    return setup
