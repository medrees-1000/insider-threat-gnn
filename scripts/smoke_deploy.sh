#!/usr/bin/env bash
# Boots the app from ONLY the files git would publish (tracked + new, minus .gitignore: so no results/, no data/) in a temp directory.
#   A. fresh venv from app/requirements.txt: real server health check, all seven tabs, memory and cold start
#   B. the repo's dev venv: full pytest and the opt-in browser tests, run against deploy_data/ (ITGNN_RESULTS=deploy_data)
# Run from the repo root:  bash scripts/smoke_deploy.sh        (new files must at least exist; they need not be committed)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"; trap 'kill ${SRV:-0} 2>/dev/null || true; rm -rf "$T"' EXIT
mkdir -p "$T/tree"; cd "$REPO" && git ls-files -z --cached --others --exclude-standard | while IFS= read -r -d '' f; do [ -e "$f" ] && printf '%s\0' "$f"; done | tar --null -T - -cf - | tar -xf - -C "$T/tree"
cd "$T/tree"; test ! -e results/ui_scores.parquet; echo "== tree: $(du -sh . | cut -f1), no results/ui_scores.parquet"
echo "== A. fresh venv from app/requirements.txt (Python 3.12)"
uv venv -q --python 3.12 "$T/venv"; uv pip install -q --python "$T/venv/bin/python" -r app/requirements.txt
PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
"$T/venv/bin/python" -m streamlit run app/streamlit_app.py --server.headless true --server.port "$PORT" >"$T/server.log" 2>&1 & SRV=$!
for _ in $(seq 60); do [ "$(curl -s "http://127.0.0.1:$PORT/_stcore/health" || true)" = ok ] && break; sleep 1; done
echo "server health: $(curl -s "http://127.0.0.1:$PORT/_stcore/health")"; kill $SRV; wait $SRV 2>/dev/null || true; SRV=
"$T/venv/bin/python" scripts/smoke_tabs.py 2>&1 | grep -v ScriptRunContext
echo "== B. full pytest from the clean tree (dev venv, no results/)"
"$REPO/.venv/bin/python" -m pytest -q
echo "== B. browser tests against deploy_data/"
ITGNN_BROWSER=1 ITGNN_RESULTS=deploy_data "$REPO/.venv/bin/python" -m pytest tests/browser -s -q
echo "SMOKE DEPLOY OK"
