#!/usr/bin/env bash
# Starts the model server and the Node.js server, waits until both answer, and prints the page's
# address. Ctrl-C (or ending this script any other way) stops both.
#
#   scripts/demo.sh
#
# Environment: CHECK_ADAPTER (default models/08/qwen3-vl-2b/adapter), CHECK_MODEL_PORT (8080), PORT (3000),
# DEMO_LOGS (runs/demo); the Node.js server also reads DEPOSITS_DIR, ACCOUNT_LENGTHS and READING_MINUTES.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PORT="${CHECK_MODEL_PORT:-8080}"
PORT="${PORT:-3000}"
LOGS="${DEMO_LOGS:-$REPO/runs/demo}"
mkdir -p "$LOGS"

pids=()
stop() {
  trap - EXIT
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
  echo "stopped"
}
trap stop EXIT
trap 'exit 130' INT TERM   # exiting runs stop

for port in "$MODEL_PORT" "$PORT"; do
  if curl -s -o /dev/null "http://127.0.0.1:$port/"; then
    echo "port $port is already in use" >&2
    exit 1
  fi
done

echo "starting the model server (log: $LOGS/model.log)"
(cd "$REPO" && HSA_ENABLE_DXG_DETECTION=1 CHECK_MODEL_PORT="$MODEL_PORT" exec .venv/bin/python -m serving.server) \
  >"$LOGS/model.log" 2>&1 &
pids+=($!)

echo "starting the Node.js server (log: $LOGS/node.log)"
(cd "$REPO/node" && MODEL_URL="http://127.0.0.1:$MODEL_PORT/v1" PORT="$PORT" exec node server.js) \
  >"$LOGS/node.log" 2>&1 &
pids+=($!)

wait_for() {  # name, url, seconds
  for _ in $(seq "$3"); do
    if curl -sf -o /dev/null "$2"; then return 0; fi
    for pid in "${pids[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then echo "a server exited; see $LOGS" >&2; exit 1; fi
    done
    sleep 1
  done
  echo "$1 did not answer within $3 s; see $LOGS" >&2
  exit 1
}
wait_for "the Node.js server" "http://127.0.0.1:$PORT/" 30
wait_for "the model server" "http://127.0.0.1:$MODEL_PORT/v1/models" 300

echo "deposit page ready: http://127.0.0.1:$PORT  (model: $(curl -s "http://127.0.0.1:$MODEL_PORT/v1/models" | "$REPO/.venv/bin/python" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || echo '?'))"
echo "press Ctrl-C to stop both"
wait -n "${pids[@]}" || true
echo "a server exited; see $LOGS" >&2
