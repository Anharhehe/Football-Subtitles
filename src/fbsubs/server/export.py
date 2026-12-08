import json

from .stabilize import Cue, format_srt


def render_export(store, session_id: str, file_format: str) -> tuple[str, str]:
    extension = file_format.lower()
    if extension == "json":
        return (
            json.dumps(store.get_subtitles(session_id), ensure_ascii=False, indent=2),
            "application/json",
        )
    if extension == "txt":
        lines = [
            f"[{int(row['start_s'] // 60):02}:{int(row['start_s'] % 60):02}] "
            f"{row['english_text']}"
            for row in store.get_subtitles(session_id)
        ]
        return "\n".join(lines), "text/plain"
    if extension == "srt":
        cues = [
            Cue(
                row["text"].splitlines(),
                float(row["start_s"]),
                float(row["end_s"]),
                len(row["text"].replace("\n", "")),
            )
            for row in store.get_cues(session_id)
        ]
        return format_srt(cues), "application/x-subrip"
    raise ValueError("format must be srt, txt, or json")
