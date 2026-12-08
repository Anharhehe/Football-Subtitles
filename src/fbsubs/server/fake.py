import json
from pathlib import Path
import threading
import time

from ..models import SubtitleResult


_DEFAULT_SCRIPT = Path(__file__).resolve().parents[3] / "data" / "demo_script_es.json"


class FakePipeline:
    """Replay scripted SubtitleResult objects for demos and deterministic tests."""

    def __init__(
        self,
        script=None,
        lang: str = "es",
        realtime: bool = True,
        speed: float = 1.0,
    ):
        if speed <= 0:
            raise ValueError("speed must be greater than zero")
        self.lang = lang
        self.realtime = realtime
        self.speed = float(speed)
        self._closed = threading.Event()
        self.items = self._load_items(script)

    def _load_items(self, script):
        if script is None:
            script = _DEFAULT_SCRIPT
        if isinstance(script, (str, Path)):
            with Path(script).open(encoding="utf-8") as handle:
                script = json.load(handle)
        if isinstance(script, dict):
            script_lang = script.get("lang")
            if script_lang and self.lang == "es":
                self.lang = script_lang
            items = script.get("items")
        else:
            items = script
        if not isinstance(items, list):
            raise ValueError("fake script must be a list or contain an 'items' list")

        previous_start = -1.0
        checked = []
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"fake script item {index} must be an object")
            try:
                start_s = float(item["start_s"])
                end_s = float(item["end_s"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"fake script item {index} needs numeric timestamps") from error
            if start_s < previous_start or end_s < start_s:
                raise ValueError(f"fake script item {index} has invalid or unordered timestamps")
            if not isinstance(item.get("original", ""), str) or not isinstance(
                item.get("english", ""), str
            ):
                raise ValueError(f"fake script item {index} text fields must be strings")
            checked.append(dict(item, start_s=start_s, end_s=end_s))
            previous_start = start_s
        return checked

    def _wait_until(self, deadline: float, stopping) -> bool:
        while not self._closed.is_set() and not stopping():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.05, remaining))
        return False

    def run(self, on_result, should_stop=None):
        should_stop = should_stop or (lambda: False)
        started_at = time.monotonic()
        results = []
        for index, item in enumerate(self.items):
            if self._closed.is_set() or should_stop():
                break

            scheduled_at = started_at + item["start_s"] / self.speed
            if self.realtime and not self._wait_until(scheduled_at, should_stop):
                break
            delay_ms = max(0.0, float(item.get("delay_ms", 0.0)))
            if delay_ms and self.realtime:
                if not self._wait_until(time.monotonic() + delay_ms / 1000, should_stop):
                    break

            actual_delay_ms = (
                max(0.0, (time.monotonic() - scheduled_at) * 1000.0)
                if self.realtime else delay_ms
            )
            result = SubtitleResult(
                chunk_index=int(item.get("chunk_index", index)),
                lang=self.lang,
                start_s=item["start_s"],
                end_s=item["end_s"],
                original_text=item.get("original", ""),
                corrected_text=item.get("corrected", item.get("original", "")),
                english_text=item.get("english", ""),
                asr_ms=float(item.get("asr_ms", 0.0)),
                correction_ms=float(item.get("correction_ms", 0.0)),
                translate_ms=float(item.get("translate_ms", 0.0)),
                processing_ms=float(item.get("processing_ms", actual_delay_ms)),
                delay_ms=float(item.get("delay_ms", actual_delay_ms)),
                audio_duration_s=item["end_s"] - item["start_s"],
                rtf=float(item.get("rtf", 0.0)),
                skipped_reason=item.get("skipped_reason", ""),
                scheduled_s=item["start_s"],
                true_delay_ms=actual_delay_ms,
                source="demo",
            )
            results.append(result)
            on_result(result)
        return results

    def close(self):
        self._closed.set()
