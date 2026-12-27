#!/bin/bash
# start_comfy_relay.sh — implements AGENTS.md Rule: "ComfyUI first, always."
# Usage: ./tools/start_comfy_relay.sh [POD_ID]
#   POD_ID defaults to the last-known pod id (see tools/.last_pod_id).

POD_ID="${1:-$(cat "$(dirname "$0")/.last_pod_id" 2>/dev/null)}"
if [ -z "$POD_ID" ]; then
  echo "ERROR: no pod id given and tools/.last_pod_id is missing." >&2
  echo "Get the current pod id from the RunPod API (see /tmp/create_pod.json spec)." >&2
  exit 1
fi

# 1. Already up?
if nc -z 127.0.0.1 8188 2>/dev/null; then
  if curl -sf -m 5 http://localhost:8188/system_stats >/dev/null; then
    echo "COMFY_UP: localhost:8188 responding."
    echo "$POD_ID" > "$(dirname "$0")/.last_pod_id"
    exit 0
  fi
  echo "Port 8188 held but not responding — killing stale holder..."
  lsof -ti :8188 | xargs kill -9 2>/dev/null
  sleep 1
fi

# 2. Start the SSH tunnel relay.
echo "Starting tunnel to pod $POD_ID ..."
ssh -i "$HOME/.ssh/runpod_witchcraft" -N \
    -L 8188:localhost:8188 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes -o ConnectTimeout=15 \
    "$POD_ID@ssh.runpod.io" &
TUNNEL_PID=$!
echo "$POD_ID" > "$(dirname "$0")/.last_pod_id"

# 3. Poll until ComfyUI answers (pod may still be booting ComfyUI itself).
for i in $(seq 1 60); do
  if curl -sf -m 5 http://localhost:8188/system_stats >/dev/null 2>&1; then
    echo "COMFY_UP: localhost:8188 responding (tunnel pid $TUNNEL_PID)."
    exit 0
  fi
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "ERROR: tunnel died — pod may be down; recreate via RunPod GraphQL (/tmp/create_pod.json spec)." >&2
    exit 1
  fi
  sleep 5
done

echo "ERROR: tunnel up but ComfyUI never answered within 5 min." >&2
exit 1
