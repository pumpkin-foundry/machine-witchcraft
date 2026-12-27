#!/bin/bash
# Runs generation on a RunPod pod instead of locally, using its fp8 model
# filenames (configs/flux_api_pod.json) since the pod's CUDA GPU can use
# fp8-quantized weights, unlike the local Mac's Metal/MPS backend which
# needs full-precision files (see configs/flux_api.json).
#
# The pod must be RUNNING first -- this script does not start it for you.
# Pods are ephemeral (IDs/URLs change when a new one is created), so the
# target pod's proxy URL is never hardcoded here -- set it yourself:
#
#   export COMFYUI_URL="https://<pod-id>-8188.proxy.runpod.net"
#   ./generate_pod.sh --config prompt_capybara.json
#
# Or put COMFYUI_URL in .env to avoid re-exporting it every session.

# Change to the directory where the script is located
cd "$(dirname "$0")"

# Fall back to .env if COMFYUI_URL isn't already exported in this shell
# (generate_from_json.py itself does not load .env, so this script must).
if [ -z "$COMFYUI_URL" ] && [ -f .env ]; then
    export COMFYUI_URL=$(grep "^COMFYUI_URL=" .env | head -1 | cut -d= -f2-)
fi

if [ -z "$COMFYUI_URL" ]; then
    echo "Error: COMFYUI_URL is not set." >&2
    echo "Set it to the running pod's proxy URL first, e.g.:" >&2
    echo '  export COMFYUI_URL="https://<pod-id>-8188.proxy.runpod.net"' >&2
    exit 1
fi

.venv/bin/python generate_from_json.py --workflow configs/flux_api_pod.json "$@"
