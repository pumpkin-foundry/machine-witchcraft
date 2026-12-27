# CLAUDE.md — Machine Witchcraft
**Project:** Machine Witchcraft (formerly HTMP — High-Tactile Media Pipeline)
**Developer:** pumpkinhelmet
**Repo:** https://github.com/pumpkin-foundry/machine-witchcraft (private)

This file provides Claude Code with full context to set up and operate the Machine Witchcraft system — either locally or in cloud.

---

## Project Summary

Machine Witchcraft is a headless bulk image generation pipeline. It combines:
- A LoRA training script (Flux 1 [dev] character consistency)
- A ComfyUI orchestration wrapper (`htmp_runner.py`)
- A Magnific AI post-processing step
- A structured output store

The system runs on cloud GPU (RunPod / JarvisLabs) for ComfyUI and image generation. Local Mac (M5 Pro, 48GB) runs Ollama for prompt generation only. No local NVIDIA GPU.

---

## Environment Setup

### Prerequisites (verify before starting)

```bash
# Check Python
python3 --version  # Should be 3.11+

# Check Ollama (local prompt generation)
ollama --version

# Check cloud GPU access (RunPod or JarvisLabs — no local NVIDIA GPU)
# Spin up instance via dashboard before running pipeline
```

### 1. Clone & Configure

```bash
git clone https://github.com/pumpkin-foundry/machine-witchcraft.git
cd machine-witchcraft
cp .env.example .env
# Fill in .env — see Environment Variables section in spec
```

### 2. Build Docker Environment (Cloud GPU)

Docker/ComfyUI runs on cloud GPU instance (RunPod/JarvisLabs), not local Mac. SSH into your cloud instance and run:

```bash
docker compose build
docker compose up -d
```

ComfyUI will be available at `http://localhost:8188` after startup (via SSH tunnel if remote).

**If the container fails to start:**
- Docker/ComfyUI runs on cloud GPU instance (RunPod/JarvisLabs), not local Mac. Verify the cloud instance has NVIDIA GPUs available.

### 3. Install Python Dependencies (Host-side runner)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Running the Pipeline

### Submit a Single Job

```bash
python htmp_runner.py --job jobs/example_job.json
```

### Monitor Output

```bash
watch -n 5 ls -lh output/
```

### ComfyUI Availability (MANDATORY workflow)

**Always check for ComfyUI before submitting any generation job. If it is not up, start it first — never passively wait for it to come back.**

```bash
# 1. Check
nc -z 127.0.0.1 8188 && echo COMFY_UP || echo COMFY_DOWN

# 2. If COMFY_DOWN:
#    a. Ensure a RunPod GPU pod is running (create via /tmp/create_pod.json GraphQL
#       mutation with the RunPod API key; see /tmp/poll_runpod.sh for the retry pattern).
#    b. Open the SSH tunnel: ssh -i ~/.ssh/runpod_witchcraft -N -L 8188:127.0.0.1:8188 <pod>@ssh.runpod.io
#    c. Start ComfyUI on the pod (docker compose up -d or direct launch in /workspace).
#    d. Re-check nc -z 127.0.0.1 8188 until COMFY_UP, then submit jobs.
```

The pod/tunnel is ephemeral and drops frequently — treat COMFY_DOWN as a normal state to fix, not an error to wait out.
### Batch Submit

```bash
python htmp_runner.py --batch jobs/batch_manifest.json
```

### Monitor Output

```bash
watch -n 5 ls -lh output/
```

---

## Training a LoRA

### 1. Prepare Dataset

Place 25–30 reference images in:
```
training/datasets/[CHARACTER_ID]/images/
```

Add a JSON sidecar per image in:
```
training/datasets/[CHARACTER_ID]/metadata/
```

Format:
```json
{
  "subject_id": "CHARACTER_ID",
  "pose": "standing",
  "lighting": "natural",
  "tags": ["outdoor", "full_body"]
}
```

### 2. Configure Training

Copy and edit the template:
```bash
cp training/configs/template.yaml training/configs/[CHARACTER_ID].yaml
```

Key fields to set in config:
- `output_name`: `[CHARACTER_ID]_r32`
- `dataset_path`: `training/datasets/[CHARACTER_ID]`
- `network_dim`: `32` (or `64` for complex textures)
- `learning_rate`: `0.0004`
- `target_modules`: layers `[7, 12, 16, 20]`

### 3. Run Training

```bash
python training/train.py --config training/configs/[CHARACTER_ID].yaml
```

Checkpoints save to `training/output/[CHARACTER_ID]/checkpoints/`.
Promote the best checkpoint:
```bash
cp training/output/[CHARACTER_ID]/checkpoints/step_XXXX.safetensors \
   training/output/[CHARACTER_ID]/final/[CHARACTER_ID]_r32.safetensors
```

---

## Cloud Fallback Setup

### Fal.ai

```bash
pip install fal-client
# Set FAL_API_KEY in .env
python htmp_runner.py --job jobs/example_job.json --backend fal
```

### JarvisLabs

1. Spin up an L4 instance via JarvisLabs dashboard
2. SSH in and clone the repo
3. Run setup steps 1–3 above (skip Docker; run directly)
4. Submit jobs normally
5. Sync output back:
```bash
rclone sync remote:/machine-witchcraft/output ./output --progress
```

---

## File Structure Reference

```
machine-witchcraft/
├── CLAUDE.md               ← This file
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── requirements.txt
├── htmp_runner.py          ← Main orchestration script
├── jobs/
│   ├── example_job.json
│   └── batch_manifest.json
├── training/
│   ├── train.py
│   ├── configs/
│   ├── datasets/
│   └── output/
├── output/                 ← Generated images (gitignored)
├── comfyui/
│   ├── workflows/          ← JSON workflow definitions
│   └── custom_nodes/       ← Symlinked or vendored node packs
└── logs/
```

---

## Troubleshooting

| Problem | Likely Cause | Fix |
|---------|-------------|-----|
| ComfyUI not reachable | Container not running | `docker compose ps` → restart service |
| CUDA OOM during generation | Resolution too high | Reduce to 1024×1024 for testing |
| LoRA not loading | Path mismatch in job JSON | Verify `lora_path` is absolute or relative to project root |
| Magnific API timeout | Slow queue on their end | Increase timeout in `htmp_runner.py` (`MAGNIFIC_TIMEOUT_S`) |
| Cloud sync missing files | rclone not configured | Run `rclone config` and set up remote |

---

## Current Setup State (as of 2026-06-23)

### Local AI Stack
- **Ollama** running via `brew services start ollama`
- **Models pulled:**
  - `qwen2.5-coder:14b` — lightweight pipeline tasks (9GB)
  - `dolphin-mixtral:8x7b` — unrestricted image prompt generation (26GB)
  - `nomic-embed-text` — semantic memory embeddings (274MB)
- **REMOVED:** `llama3.3:70b` — confirmed OOM crash on 48GB system, deleted
- **Open WebUI** installed but NOT used for production — all model params set programmatically via Ollama API
- **Aider** installed but superseded by Machine Witchcraft agent (in design/planning phase)

### Model Configs
- `configs/machine-witchcraft-prompter.md` — image prompt generation (temp 0.95, tuned for explicit content, all penalties OFF); local-only (gitignored), no longer parsed by code (config loader removed in Phase 1 Inc 0)
- `configs/machine-witchcraft-planner.md` — planning tasks (temp 0.3, penalties ON); local-only (gitignored), no longer parsed by code
- NOTE: files on disk still named `enchantress-*.md` — rename pending implementation phase
- Params applied programmatically via Ollama API `options` object — no manual Open WebUI config required

### Hardware
- MacBook Pro (Mac17,8), Apple M5 Pro
- CPU: 18 cores (6 Super + 12 Performance)
- GPU: 20 cores (Metal 4) — higher-end M5 Pro config (base is 14 cores); determines Ollama Metal inference throughput
- Memory: 48GB unified (CPU + GPU share same pool)
- OS: macOS 26.3.1
- No NVIDIA GPU locally — Docker/CUDA setup requires cloud (Fal.ai or JarvisLabs)
- ComfyUI + Flux 1 [dev] weights (~24GB) run on cloud GPU instance (RunPod/JarvisLabs) — not installed locally

### Next Steps
1. Review and approve design doc at `docs/superpowers/specs/2026-06-23-machine-witchcraft-agent-design.md`
2. Write implementation plan (writing-plans skill)
3. Rename config files: `enchantress-*.md` → `machine-witchcraft-*.md`
4. Install ComfyUI on RunPod/JarvisLabs instance (cloud GPU)
5. Download Flux 1 [dev] weights on cloud instance
6. Build `agent/` scaffold (Pydantic models; witchcraft.py and the ReAct loop were removed in Phase 1 Inc 0)

---

## Multi-Agent Review Loop

Every code change and doc change must go through this review loop before being considered complete.

### Workflow

1. **Commit the change** with a clear commit message describing what changed and why
2. **Trigger the review loop:**
   ```bash
   python tools/review_loop.py <changed_file_path>
   ```
   This will:
   - Write `/tmp/mw_request.json` with commit hash, changed files, and review instructions
   - Send keys to agy (Antigravity CLI, tmux `witchcraft:0`) to trigger Gemini review
   - Call Mistral API directly for a second independent review
   - Cross-analyze both reviews
   - Save report to `tools/judge_reports/`

3. **agy reviews** in its tmux pane (`witchcraft:0`) — user watches live
4. **User approves** agy's findings in the agy window
5. **agy sends back** via `bash tools/send_to_cc.sh` → reads `/tmp/mw_agy_review.json`, transforms to `/tmp/mw_response.json` → pings CC pane
6. **CC receives** the cross-analysis and presents priority fix list to user
7. **User decides** what to fix → CC implements → loop repeats

### JSON Handshake Format

**CC → agy** (`/tmp/mw_request.json`):
```json
{
  "commit_hash": "...",
  "commit_message": "...",
  "doc_path": "path/to/reviewed/file",
  "changed_files": ["list", "of", "changed", "files"],
  "focus": "what to focus the review on",
  "review_request": "specific review instructions",
  "timestamp": "ISO datetime",
  "respond_via": "bash /Users/raygoel/machine-witchcraft/tools/send_to_cc.sh"
}
```

**agy → CC** (`/tmp/mw_agy_review.json` → transformed by `send_to_cc.sh` → `/tmp/mw_response.json`):
```json
{
  "reviewer": "agy (Gemini 3.1 Pro)",
  "commit_hash": "...",
  "timestamp": "ISO datetime",
  "findings": "full review text",
  "critical_count": 3,
  "approved_by_user": true
}
```

### Reviewer Roles
- **agy (Gemini 3.1 Pro)** — interactive, visible in tmux `witchcraft:0`, user watches live
- **Mistral (mistral-large-latest)** — CC calls API directly, programmatic, fast

### Tools
- `tools/review_loop.py` — main orchestrator (run this after every commit)
- `tools/send_to_agy.py` — sends request to agy pane
- `tools/send_to_cc.sh` — agy calls this to return findings (transforms `/tmp/mw_agy_review.json` → `/tmp/mw_response.json`, pings CC)
- `tools/judge.py` — standalone judge (no tmux, for one-off reviews)
- `tools/judge_reports/` — saved reports from every review run

---

## Notes for Claude Code

- All secrets are in `.env` — never hardcode or print them
- The `output/` directory is gitignored — do not attempt to commit it
- Job IDs are UUIDs — generate with `python -c "import uuid; print(uuid.uuid4())"`
- When editing `htmp_runner.py`, preserve the existing logging format — logs are parsed downstream
- `training/output/` can be large — do not copy or move without explicit instruction
- If asked to test the pipeline end-to-end, use the `jobs/example_job.json` spec at 512×512 resolution to keep it fast
