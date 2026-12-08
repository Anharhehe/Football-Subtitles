from dataclasses import asdict, dataclass
import json
import re
import time

from ..config import LLM_TIMEOUT_S, RAG_BM25_MAX, RAG_MAX_CHUNKS, RAG_MAX_FACTS
from .llm import LLMUnavailable
from .tagger import tag_text


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FENCE_RE = re.compile(r"\A\s*```(?:json)?\s*(.*?)\s*```\s*\Z", re.I | re.S)
_STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "been", "but", "by",
    "again", "commentator", "did", "do", "does", "earliest", "first", "for", "from",
    "game", "has", "have", "he", "her", "him", "his", "how", "i", "in",
    "is", "it", "its", "latest", "last", "many", "match", "me", "most",
    "of", "on", "opening", "or", "our", "please", "recent",
    "say", "said", "she", "so", "that", "the", "their", "them", "there",
    "these", "they", "this", "those", "times", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "whom", "why", "with", "you",
}

_INTENTS = {
    "goal": {
        "pattern": re.compile(
            r"\b(?:goal|goals|score|scores|scored|scoring|scorer|net|netted)\b",
            re.I,
        ),
        "terms": {"goal", "goals", "score", "scores", "scored", "scoring", "scorer", "net", "netted"},
        "synonyms": ("goal", "scored", "scores", "scoring", "net"),
    },
    "redcard": {
        "pattern": re.compile(r"\bred[\s-]+cards?\b|\bsent\s+off\b|\bsending[\s-]+off\b", re.I),
        "terms": {"red", "card", "cards", "sent", "sending", "off"},
        "synonyms": ("red card", "sent off", "sending off"),
    },
    "yellowcard": {
        "pattern": re.compile(r"\byellow[\s-]+cards?\b|\bbooked\b|\bcautioned\b", re.I),
        "terms": {"yellow", "card", "cards", "booked", "cautioned"},
        "synonyms": ("yellow card", "booked", "cautioned"),
    },
    "penalty": {
        "pattern": re.compile(r"\bpenalt(?:y|ies)\b|\bspot\s+kick\b", re.I),
        "terms": {"penalty", "penalties", "spot", "kick"},
        "synonyms": ("penalty", "penalties", "spot kick"),
    },
    "offside": {
        "pattern": re.compile(r"\boff[\s-]?side\b", re.I),
        "terms": {"offside", "side"},
        "synonyms": ("offside", "off-side"),
    },
    "corner": {
        "pattern": re.compile(r"\bcorners?\b", re.I),
        "terms": {"corner", "corners"},
        "synonyms": ("corner", "corner kick"),
    },
    "freekick": {
        "pattern": re.compile(r"\bfree[\s-]+kicks?\b", re.I),
        "terms": {"free", "kick", "kicks"},
        "synonyms": ("free kick", "free-kick"),
    },
    "substitution": {
        "pattern": re.compile(
            r"\bsubstitutions?\b|\bsubstituted\b|\bsubstitute\b|\bcomes?\s+on\b|"
            r"\bcoming\s+on\b|\breplaces?\b|\breplaced\s+by\b",
            re.I,
        ),
        "terms": {"substitution", "substitutions", "substituted", "substitute", "comes", "coming", "on", "replaces", "replaced"},
        "synonyms": ("substitution", "substitute", "comes on", "replaced"),
    },
    "var": {
        "pattern": re.compile(r"\bVAR\b|\bvideo\s+assistant\s+referee\b", re.I),
        "terms": {"var", "video", "assistant", "referee"},
        "synonyms": ("VAR", "video assistant referee"),
    },
    "injury": {
        "pattern": re.compile(r"\binjur(?:y|ed|ies)\b", re.I),
        "terms": {"injury", "injured", "injuries"},
        "synonyms": ("injury", "injured"),
    },
    "save": {
        "pattern": re.compile(r"\bsaves?\b|\bsaved\b|\bsaving\b", re.I),
        "terms": {"save", "saves", "saved", "saving"},
        "synonyms": ("save", "saved", "saves"),
    },
    "foul": {
        "pattern": re.compile(r"\bfouls?\b|\bfouled\b|\bfouling\b|\bhandball\b", re.I),
        "terms": {"foul", "fouls", "fouled", "fouling", "handball"},
        "synonyms": ("foul", "fouled", "handball"),
    },
    "kickoff": {
        "pattern": re.compile(r"\bkick[\s-]?off\b|\bunder\s+way\b|\bunderway\b", re.I),
        "terms": {"kickoff", "kick", "off", "underway", "way"},
        "synonyms": ("kickoff", "kick off", "underway"),
    },
    "halftime": {
        "pattern": re.compile(r"\bhalf[\s-]?time\b", re.I),
        "terms": {"halftime", "half", "time"},
        "synonyms": ("halftime", "half time"),
    },
    "fulltime": {
        "pattern": re.compile(r"\bfull[\s-]?time\b|\bfinal\s+whistle\b", re.I),
        "terms": {"fulltime", "full", "time", "final", "whistle"},
        "synonyms": ("fulltime", "full time", "final whistle"),
    },
}

_FIRST_RE = re.compile(r"\b(?:first|earliest|opening)\b", re.I)
_LAST_RE = re.compile(r"\b(?:last|latest|most\s+recent)\b", re.I)
_COUNT_RE = re.compile(r"\bhow\s+many\b", re.I)

_SYSTEM_PROMPT = """You answer questions about a football match using ONLY the numbered transcript lines and the match facts provided. The transcript is machine-translated live commentary and can contain errors.
Rules:
1. If the lines do not clearly contain the answer, return found=false. Never guess and never use outside knowledge about real matches or players.
2. Cite the ids of the lines you used.
3. Mention the timestamps (mm:ss) of those lines in your answer.
4. If the evidence is unclear or contradictory, say so in the answer and still cite the lines.
5. Always write the answer in English, regardless of the question or transcript language.
Return ONLY JSON: {"found": true or false, "answer": "...", "citations": [line ids]}"""


@dataclass(frozen=True)
class Answer:
    answer: str
    found: bool
    mode: str
    citations: list[dict]
    latency_ms: float
    covers_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(text or "")]


def _understand(question: str):
    lowered = question.casefold()
    tokens = _tokens(question)
    intent_tags = [
        tag for tag, item in _INTENTS.items()
        if item["pattern"].search(lowered)
    ]
    order = "asc"
    if _COUNT_RE.search(lowered):
        order = "count"
    elif _LAST_RE.search(lowered):
        order = "desc"
    elif _FIRST_RE.search(lowered):
        order = "asc"

    removed_intent_terms = set()
    for tag in intent_tags:
        removed_intent_terms.update(_INTENTS[tag]["terms"])
    keywords = [
        token for token in tokens
        if token not in _STOPWORDS and token not in removed_intent_terms
    ]
    search_terms = list(keywords)
    for tag in intent_tags:
        search_terms.extend(_INTENTS[tag]["synonyms"])
    return intent_tags, order, keywords, list(dict.fromkeys(search_terms))


def _fts_query(terms: list[str]) -> str:
    quoted = []
    for term in terms:
        term = term.replace('"', '""').strip()
        if term:
            quoted.append(f'"{term}"')
    return " OR ".join(dict.fromkeys(quoted))


def _mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60:02}:{total % 60:02}"


def _dedupe_rows(rows: list[dict]) -> list[dict]:
    unique = {}
    for row in rows:
        if row.get("id") is not None:
            unique.setdefault(row["id"], row)
    return list(unique.values())


def _is_goal_evidence(row: dict, lang: str, store) -> bool:
    if "goal" in str(row.get("tags", "")).split():
        return True
    return "goal" in tag_text(
        row.get("english_text", ""),
        row.get("corrected_text", ""),
        lang,
        getattr(store, "glossary", None),
    )


def _format_citation(row: dict) -> dict:
    return {
        "id": row["id"],
        "start_s": float(row["start_s"]),
        "end_s": float(row["end_s"]),
        "english": row.get("english_text", ""),
        "original": row.get("original_text", ""),
    }


def _format_fact_citation(row: dict) -> dict:
    return {
        "id": f"F{row['id']}",
        "start_s": None,
        "end_s": None,
        "english": row.get("text", ""),
        "original": "",
    }


def _parse_response(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("LLM response must be text")
    fenced = _FENCE_RE.fullmatch(raw)
    if fenced:
        raw = fenced.group(1)
    parsed = json.loads(raw)
    if (
        not isinstance(parsed, dict)
        or not isinstance(parsed.get("found"), bool)
        or not isinstance(parsed.get("answer"), str)
        or not isinstance(parsed.get("citations"), list)
    ):
        raise ValueError("LLM response does not match the answer schema")
    if parsed["found"] and not parsed["answer"].strip():
        raise ValueError("a found answer must contain text")
    return parsed


def _retrieve(store, session: dict, session_id: str, question: str):
    intent_tags, order, keywords, search_terms = _understand(question)
    if order == "count":
        tagged_limit = 15
    elif order in ("asc", "desc") and (
        _FIRST_RE.search(question) or _LAST_RE.search(question)
    ):
        tagged_limit = 3
    else:
        tagged_limit = RAG_MAX_CHUNKS

    tagged_rows = []
    if intent_tags:
        tagged_rows = store.get_tagged(
            session_id,
            intent_tags,
            order="desc" if order == "desc" else "asc",
            limit=tagged_limit,
        )

    transcript_query = _fts_query(search_terms)
    fts_rows = (
        store.search(session_id, transcript_query, limit=RAG_MAX_CHUNKS)
        if transcript_query else []
    )
    fts_rows = [
        row for row in fts_rows
        if "goal" not in intent_tags or _is_goal_evidence(row, session["lang"], store)
    ]

    transcript_rows = _dedupe_rows(tagged_rows + fts_rows)[:RAG_MAX_CHUNKS]
    transcript_rows.sort(key=lambda row: (float(row["start_s"]), int(row["id"])))

    match_id = session.get("match_id")
    fixed_facts = []
    if match_id:
        for phrase in ("Home team", "Away team", "Referee"):
            fixed_facts.extend(
                store.search_facts(match_id, _fts_query([phrase]), limit=1)
            )
    matched_facts = []
    facts_query = _fts_query(keywords)
    if match_id and facts_query:
        matched_facts = store.search_facts(
            match_id, facts_query, limit=RAG_MAX_FACTS
        )

    facts = _dedupe_rows(fixed_facts + matched_facts)
    facts.sort(
        key=lambda row: (
            0 if row.get("text", "").startswith("Home team:") else
            1 if row.get("text", "").startswith("Away team:") else
            2 if row.get("text", "").startswith("Referee:") else 3,
            int(row["id"]),
        )
    )
    facts = facts[:RAG_MAX_FACTS]
    return {
        "intent_tags": intent_tags,
        "order": order,
        "keywords": keywords,
        "tagged_rows": tagged_rows,
        "transcript_rows": transcript_rows,
        "fts_rows": fts_rows,
        "matched_facts": matched_facts,
        "facts": facts,
    }


def _context(retrieval: dict, covers_s: float) -> tuple[str, dict[str, dict]]:
    citations = {}
    sections = ["MATCH FACTS:"]
    for fact in retrieval["facts"]:
        citation = _format_fact_citation(fact)
        citations[str(citation["id"])] = citation
        sections.append(f"[{citation['id']}] {fact['text']}")

    sections.append(
        f"TRANSCRIPT SO FAR (covers 00:00 to {_mmss(covers_s)}):"
    )
    for row in retrieval["transcript_rows"]:
        citation = _format_citation(row)
        citations[str(citation["id"])] = citation
        sections.append(
            f"[#{row['id']} | {_mmss(row['start_s'])}-{_mmss(row['end_s'])}] "
            f"EN: {row.get('english_text', '')} | "
            f"ORIGINAL: {row.get('original_text', '')}"
        )
    return "\n".join(sections), citations


def _not_found_text(session: dict, covers_s: float) -> str:
    coverage = _mmss(covers_s)
    if session.get("status") in {"running", "loading", "stopping"}:
        return f"That hasn't been said yet. The transcript so far covers 00:00 to {coverage}."
    return f"That wasn't mentioned in this transcript (it covers 00:00 to {coverage})."


def _answer(
    store,
    session_id: str,
    question: str,
    text: str,
    found: bool,
    mode: str,
    citations: list[dict],
    covers_s: float,
    started_at: float,
) -> Answer:
    answer = Answer(
        answer=text,
        found=found,
        mode=mode,
        citations=citations,
        latency_ms=(time.perf_counter() - started_at) * 1000.0,
        covers_s=covers_s,
    )
    store.log_qa(
        session_id,
        question,
        answer.answer,
        found=answer.found,
        mode=answer.mode,
        citations=answer.citations,
        latency_ms=answer.latency_ms,
    )
    return answer


def _extractive_answer(
    store,
    session_id: str,
    question: str,
    retrieval: dict,
    covers_s: float,
    started_at: float,
) -> Answer:
    rows = retrieval["tagged_rows"] or retrieval["transcript_rows"]
    if rows:
        reverse = retrieval["order"] == "desc"
        selected = sorted(
            _dedupe_rows(rows),
            key=lambda row: (float(row["start_s"]), int(row["id"])),
            reverse=reverse,
        )[:3]
        citations = [_format_citation(row) for row in selected]
        excerpts = [
            f"[{_mmss(row['start_s'])}] {row.get('english_text', '')}"
            for row in selected
        ]
        text = "Closest lines I found:\n" + "\n".join(excerpts)
    else:
        facts = retrieval["matched_facts"][:3]
        citations = [_format_fact_citation(fact) for fact in facts]
        excerpts = [f"- {fact['text']}" for fact in facts]
        text = "Closest match facts:\n" + "\n".join(excerpts)
    return _answer(
        store, session_id, question, text, True, "extractive",
        citations, covers_s, started_at,
    )


def answer_question(store, llm, session_id: str, question: str) -> Answer:
    """Answer only from transcript rows and match facts stored for this session."""
    started_at = time.perf_counter()
    session = next(
        (item for item in store.list_sessions() if item["id"] == session_id),
        None,
    )
    if session is None:
        raise KeyError(f"Unknown session: {session_id}")

    covers_s = store.coverage_s(session_id)
    retrieval = _retrieve(store, session, session_id, question)
    tagged_rows = retrieval["tagged_rows"]
    fts_relevant = any(
        float(row.get("score", 0.0)) <= RAG_BM25_MAX
        for row in retrieval["fts_rows"]
    )
    facts_relevant = bool(retrieval["matched_facts"])
    if not tagged_rows and not fts_relevant and not facts_relevant:
        return _answer(
            store,
            session_id,
            question,
            _not_found_text(session, covers_s),
            False,
            "gate",
            [],
            covers_s,
            started_at,
        )

    context, allowed_citations = _context(retrieval, covers_s)
    user_prompt = f"QUESTION:\n{question}\n\n{context}"
    if llm is None:
        return _extractive_answer(
            store, session_id, question, retrieval, covers_s, started_at
        )

    raw = None
    parsed = None
    retry_prompt = user_prompt
    for attempt in range(2):
        try:
            raw = llm.complete(_SYSTEM_PROMPT, retry_prompt, timeout=LLM_TIMEOUT_S)
        except (LLMUnavailable, TimeoutError):
            return _extractive_answer(
                store, session_id, question, retrieval, covers_s, started_at
            )
        try:
            parsed = _parse_response(raw)
            break
        except (ValueError, json.JSONDecodeError):
            parsed = None
            if attempt == 0:
                retry_prompt = (
                    user_prompt
                    + "\n\nYour previous response was invalid. Return only valid JSON "
                    'with the required found, answer, and citations fields.'
                )

    if parsed is None:
        return _extractive_answer(
            store, session_id, question, retrieval, covers_s, started_at
        )
    if not parsed["found"]:
        return _answer(
            store,
            session_id,
            question,
            _not_found_text(session, covers_s),
            False,
            "llm",
            [],
            covers_s,
            started_at,
        )

    requested_citations = parsed["citations"]
    if not requested_citations or any(
        str(citation) not in allowed_citations for citation in requested_citations
    ):
        return _answer(
            store,
            session_id,
            question,
            _not_found_text(session, covers_s),
            False,
            "llm",
            [],
            covers_s,
            started_at,
        )

    citations = [allowed_citations[str(citation)] for citation in requested_citations]
    return _answer(
        store,
        session_id,
        question,
        parsed["answer"],
        True,
        "llm",
        citations,
        covers_s,
        started_at,
    )
