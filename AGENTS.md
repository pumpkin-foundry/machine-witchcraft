# AGENTS.md — machine-witchcraft

## Standing Workflow Rules

1. **ComfyUI first, always.** Before any image-generation task, check ComfyUI is up: `nc -z 127.0.0.1 8188`. If it's down, start the SSH tunnel to the RunPod pod before doing anything else:

   ```
   ssh -i ~/.ssh/runpod_witchcraft -N -L 8188:localhost:8188 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes <POD_ID>@ssh.runpod.io &
   ```

   - The local endpoint `http://localhost:8188` is served by this SSH tunnel relay — ComfyUI itself runs on the RunPod pod (see `/tmp/create_pod.json` for pod/GPU spec).
   - Get the current pod ID from the RunPod API or pod list; the tunnel will fail immediately if the pod is down, and a new pod may need to be created via the RunPod GraphQL API (key + payload in `/tmp/create_pod.json`).
   - If a stale relay process holds port 8188 but connections fail, kill it (find PID via `lsof -i :8188`) and restart the tunnel.
   - Verify after starting: `curl -s http://localhost:8188/system_stats` should return JSON.

2. **Discuss before applying new models/LoRAs.** When researching and finding new libraries, models, or LoRAs (like skin imperfections, body anatomy, etc.), DO NOT download or use them immediately. Present your findings to the user first, explain what they do, and wait for their approval before injecting them into the generation stack.

3. **Generation entry point.** Use `generate_from_json.py --config <prompt>.json` (uses `agent.comfy.ComfyUIClient`, which reads `COMFYUI_URL` env, defaulting to `http://localhost:8188`).

## Resuming After a Restart

Processes die on restart; the repo is the source of truth. Resume checklist:

1. **Relay**: `./tools/start_comfy_relay.sh` (pod id auto-recalled from `tools/.last_pod_id`; pass one explicitly to override).
2. **Configs are local**: `prompt*.json` job configs are gitignored and live only on this machine.
3. **Latest outputs**: `output/saree_sofa_pov/e8ff4640-9cb5-423e-b4f0-7d5cf72f3a24.png` (Gen 2, sofa POV — landed as eye-level close-up rather than the low looming angle; next run should iterate on seed/framing).
4. **Waiter pattern** for flaky ComfyUI: background-poll `/system_stats`, then fire `generate_from_json.py --config prompt_sofa.json` once it responds (template in `/tmp/gen2_waiter.log` if still present; otherwise recreate).

## Known Quirks

- ComfyUI generations are intermittently flaky/slow; the waiter pattern (background poller that fires the generate script once the endpoint responds) works well — see `/tmp/gen2_waiter.log` template.
