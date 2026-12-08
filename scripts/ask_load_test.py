import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import tempfile
import threading
import time


class SlowFakeLLM:
    provider = "fake-slow"
    available = True

    def __init__(self, delay_s=5.0):
        self.delay_s = delay_s
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, *args, **kwargs):
        if len(args) != 2:
            raise TypeError("complete expects a system and user message")
        timeout = kwargs.get("timeout", 20)
        if timeout < 0:
            raise ValueError("timeout must be non-negative")
        with self._lock:
            self.calls += 1
        time.sleep(self.delay_s)
        return json.dumps({
            "found": False,
            "answer": "That was not mentioned.",
            "citations": [],
        })


def _delay_stats(rows):
    delays = sorted(
        float(row["true_delay_ms"])
        for row in rows
        if row.get("true_delay_ms") is not None
    )
    if not delays:
        raise RuntimeError("The session produced no true_delay_ms measurements")
    p95_index = max(0, math.ceil(len(delays) * 0.95) - 1)
    return {
        "mean": sum(delays) / len(delays),
        "p95": delays[p95_index],
        "max": delays[-1],
    }


def _wait_for_session(client, manager, session_id, ask_questions, interval_s):
    pending = []
    executor = ThreadPoolExecutor(max_workers=8)
    next_question = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if ask_questions and now >= next_question:
                pending.append(executor.submit(
                    client.post,
                    "/api/ask",
                    json={
                        "session_id": session_id,
                        "question": "Who wears number 7?",
                    },
                ))
                next_question += interval_s

            status = client.get("/api/session").json().get("status")
            session = manager._active
            display_done = (
                session is None
                or session.session_id != session_id
                or session.display_done.is_set()
            )
            if status in {"finished", "stopped", "error"} and display_done:
                break
            time.sleep(0.05)

        for response_future in pending:
            response = response_future.result()
            if response.status_code != 200:
                raise RuntimeError(
                    f"/api/ask failed ({response.status_code}): {response.text}"
                )
        return client.get(
            "/api/transcript", params={"session_id": session_id}
        ).json()["subtitles"]
    finally:
        executor.shutdown(wait=True)


def _run_once(client, manager, match_id, ask_questions, interval_s):
    response = client.post(
        "/api/session/start",
        json={
            "match_id": match_id,
            "lang": "es",
            "source": {"type": "live"},
            "options": {"realtime": True},
        },
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Could not start load-test session ({response.status_code}): "
            f"{response.text}"
        )
    rows = _wait_for_session(
        client,
        manager,
        response.json()["session_id"],
        ask_questions,
        interval_s,
    )
    return _delay_stats(rows)


def _truncate_script(script_path, duration_s):
    with Path(script_path).open(encoding="utf-8") as handle:
        script = json.load(handle)
    if duration_s is None:
        return script
    items = [
        dict(item, end_s=min(float(item["end_s"]), duration_s))
        for item in script["items"]
        if float(item["start_s"]) < duration_s
    ]
    if not items:
        raise ValueError("--duration is shorter than the first demo item")
    if max(float(item["start_s"]) for item in items) < duration_s:
        items.append({
            "start_s": duration_s,
            "end_s": duration_s + 1,
            "original": "Fin de la prueba de carga.",
            "english": "Load test continues.",
        })
    return dict(script, items=items)


def _passes(baseline_p95, loaded_p95):
    return loaded_p95 <= baseline_p95 * 1.1 or loaded_p95 <= baseline_p95 + 300


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure ask API subtitle-delay isolation.")
    parser.add_argument("--script", default="data/demo_script_es.json")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--ask-interval", type=float, default=2.0)
    parser.add_argument("--llm-delay", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.speed <= 0 or args.ask_interval <= 0 or args.llm_delay < 0:
        parser.error("--speed and --ask-interval must be positive; --llm-delay cannot be negative")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")

    from fastapi.testclient import TestClient

    from fbsubs.server.app import create_app

    script = _truncate_script(args.script, args.duration)
    llm = SlowFakeLLM(args.llm_delay)
    with tempfile.TemporaryDirectory(prefix="fbsubs-ask-load-") as temp_dir:
        root = Path(temp_dir)
        app = create_app(
            db_path=root / "load-test.sqlite",
            upload_dir=root / "uploads",
            demo=True,
            demo_script=script,
            demo_realtime=True,
            llm=llm,
        )
        with TestClient(app) as client:
            parsed = client.post(
                "/api/match/parse",
                json={
                    "text": (
                        "Home: Liverpool\n7 Mohamed Salah (FW)\n"
                        "Away: Real Madrid\n9 Karim Benzema (FW)"
                    )
                },
            )
            if parsed.status_code != 200:
                raise RuntimeError(f"Could not create test lineup: {parsed.text}")
            saved = client.post(
                "/api/match",
                json={"setup": parsed.json()["setup"]},
            )
            if saved.status_code != 200:
                raise RuntimeError(f"Could not save test lineup: {saved.text}")
            match_id = saved.json()["match_id"]
            manager = app.state.session_manager

            baseline = _run_once(
                client,
                manager,
                match_id,
                ask_questions=False,
                interval_s=args.ask_interval,
            )
            loaded = _run_once(
                client,
                manager,
                match_id,
                ask_questions=True,
                interval_s=args.ask_interval,
            )

    if llm.calls == 0:
        raise RuntimeError("The load-test questions did not reach the fake LLM")

    print("Run      mean true_delay_ms   p95 true_delay_ms   max true_delay_ms")
    print(
        f"A        {baseline['mean']:>17.1f}   {baseline['p95']:>17.1f}   "
        f"{baseline['max']:>17.1f}"
    )
    print(
        f"B        {loaded['mean']:>17.1f}   {loaded['p95']:>17.1f}   "
        f"{loaded['max']:>17.1f}"
    )
    passed = _passes(baseline["p95"], loaded["p95"])
    print(
        f"{'PASS' if passed else 'FAIL'}: ask traffic "
        f"{'stayed within' if passed else 'exceeded'} the subtitle-delay tolerance."
    )
    print(f"Fake LLM calls: {llm.calls}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
