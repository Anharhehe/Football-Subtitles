#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
temp_root="$(mktemp -d "${TMPDIR:-/tmp}/fbsubs-fresh.XXXXXX")"
server_pid=""
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  rm -rf -- "$temp_root"
}
trap cleanup EXIT

python -m venv "$temp_root/.venv"
python_bin="$temp_root/.venv/bin/python"
"$python_bin" -m pip install -r "$repo/requirements.txt"
"$python_bin" -m pip install -e "$repo"
(cd "$repo" && "$python_bin" -m pytest -q)

port="$("$python_bin" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
(cd "$temp_root" && "$python_bin" -m fbsubs.cli serve --demo --host 127.0.0.1 --port "$port") \
  >"$temp_root/server.log" 2>&1 &
server_pid=$!
"$python_bin" - "$port" <<'PY'
import sys
import time
from urllib.request import urlopen

url = f"http://127.0.0.1:{sys.argv[1]}/api/config"
for _ in range(60):
    try:
        with urlopen(url, timeout=2) as response:
            if response.status == 200:
                print("PASS: fresh install, tests, and demo /api/config check")
                raise SystemExit(0)
    except Exception:
        time.sleep(0.5)
raise SystemExit(f"FAIL: demo server did not become ready at {url}")
PY
