#!/usr/bin/env bash
# Machine Witchcraft pod entrypoint (PID 1 = tini; propagates SIGTERM).
#
# Ordering is a billing-safety property: the budget watchdog starts FIRST (before anything that
# can fail on the network volume or sshd) and logs to the container filesystem, never the
# volume. Volume setup and sshd are non-fatal: they log ERROR and the pod keeps its backstop.
set -euo pipefail

mkdir -p /run/mw

# 1. Budget/idle watchdog, supervised: restarted whenever it exits. Output goes to the
#    container stdout (docker logs) AND /run/mw/watchdog.log.
run_watchdog() {
  local rc
  while true; do
    set +e
    /usr/local/bin/mw-watchdog 2>&1 | tee -a /run/mw/watchdog.log
    rc="${PIPESTATUS[0]}"
    set -e
    echo "[entrypoint] mw-watchdog exited rc=${rc}; restarting" >&2
    if [[ "$rc" == "0" ]]; then
      sleep 60  # confirmed-terminated pod is on its way out; do not hammer the API
    else
      sleep 2
    fi
  done
}
run_watchdog &
WATCHDOG_PID=$!

# 2. Volume directories (non-fatal).
mkdir -p /workspace/mw/{input,output,hf_cache,torch_cache,annotators,ultralytics_cfg,logs} || echo "[entrypoint] ERROR: cannot create the volume dirs (volume missing/full?); continuing" >&2

export HF_HOME="/workspace/mw/hf_cache"
export TORCH_HOME="/workspace/mw/torch_cache"
export YOLO_CONFIG_DIR="/workspace/mw/ultralytics_cfg"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
if [[ "${MW_ALLOW_DOWNLOADS:-0}" == "1" ]]; then
  export HF_HUB_OFFLINE=0
fi

COMFY_LOG=/workspace/mw/logs/comfyui.log
if [[ ! -w /workspace/mw/logs ]]; then
  COMFY_LOG=/run/mw/comfyui.log
  echo "[entrypoint] ERROR: volume log dir not writable; ComfyUI logs go to ${COMFY_LOG}" >&2
fi

# Symlink models dir to read-only RunPod volume; NEVER symlink custom_nodes.
if [[ -d /workspace/runpod-slim/ComfyUI/models ]]; then
  { rm -rf /opt/ComfyUI/models && ln -s /workspace/runpod-slim/ComfyUI/models /opt/ComfyUI/models; } || echo "[entrypoint] ERROR: could not link the models dir; continuing" >&2
fi

# 3. SSH from MW_SSH_PUBKEY or RunPod's PUBLIC_KEY. Host keys are generated HERE (never baked
#    into an image layer) so every pod has its own. Failure is non-fatal.
SSH_KEY="${MW_SSH_PUBKEY:-${PUBLIC_KEY:-}}"
if [[ -n "$SSH_KEY" ]]; then
  mkdir -p /root/.ssh || echo "[entrypoint] ERROR: cannot create /root/.ssh" >&2
  chmod 700 /root/.ssh || true
  printf '%s\n' "$SSH_KEY" > /root/.ssh/authorized_keys || echo "[entrypoint] ERROR: cannot write authorized_keys" >&2
  chmod 600 /root/.ssh/authorized_keys || true
  ssh-keygen -A || echo "[entrypoint] ERROR: ssh-keygen -A failed" >&2
  /usr/sbin/sshd || echo "[entrypoint] ERROR: sshd failed to start; watchdog still active" >&2
  echo "[entrypoint] sshd start attempted on 22/tcp"
else
  echo "[entrypoint] ERROR: neither MW_SSH_PUBKEY nor PUBLIC_KEY set; sshd NOT started (watchdog still active)" >&2
fi

# ComfyUI supervisor loop: 127.0.0.1:8188 only; stops after 5 crashes in 5 min.
declare -a CRASH_TIMES=()
BACKOFF=2

cleanup() {
  echo "[entrypoint] SIGTERM received; shutting down"
  if [[ -f /run/mw/comfy.pid ]]; then
    kill -TERM "$(cat /run/mw/comfy.pid)" 2>/dev/null || true
  fi
  kill -TERM "$WATCHDOG_PID" 2>/dev/null || true
  exit 0
}
trap cleanup SIGTERM SIGINT

while true; do
  /opt/venv/bin/python /opt/ComfyUI/main.py \
    --listen 127.0.0.1 \
    --port 8188 \
    --extra-model-paths-config /opt/ComfyUI/extra_model_paths.yaml \
    --input-directory /workspace/mw/input \
    --output-directory /workspace/mw/output \
    >> "$COMFY_LOG" 2>&1 &
  COMFY_PID=$!
  echo "$COMFY_PID" > /run/mw/comfy.pid

  set +e
  wait "$COMFY_PID"
  RC=$?
  set -e

  NOW=$(date +%s)
  NEW_TIMES=()
  for t in "${CRASH_TIMES[@]:-}"; do
    if [[ -n "$t" ]] && (( NOW - t <= 300 )); then
      NEW_TIMES+=("$t")
    fi
  done
  NEW_TIMES+=("$NOW")
  CRASH_TIMES=("${NEW_TIMES[@]}")

  if (( ${#CRASH_TIMES[@]} >= 5 )); then
    echo "ComfyUI crashed 5 times within 5 minutes (last rc=$RC)" > /run/mw/comfy.failed
    echo "[entrypoint] wrote /run/mw/comfy.failed; holding for watchdog/PodManager" >&2
    wait "$WATCHDOG_PID" || true
    exit 1
  fi

  echo "[entrypoint] ComfyUI exited rc=$RC; restarting in ${BACKOFF}s" >&2
  sleep "$BACKOFF"
  BACKOFF=$(( BACKOFF < 30 ? BACKOFF * 2 : 30 ))
done
