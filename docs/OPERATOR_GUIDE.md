# Machine Witchcraft Operator's Guide

**Version:** 2026-09-18  
**For:** Ray Goel (operator)  
**Project:** Headless Flux.1-dev bulk image generation pipeline  
**Status:** Operational — ready for standalone use without AI assistant

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Environment Setup](#environment-setup)
3. [RunPod Pod Lifecycle](#runpod-pod-lifecycle)
4. [Running a Single Generation Job](#running-a-single-generation-job)
5. [Writing and Revising Prompts with Gemma 4](#writing-and-revising-prompts-with-gemma-4)
6. [Choosing Pose References from ControlNet Skeletons](#choosing-pose-references-from-controlnet-skeletons)
7. [Outfit Swap / Virtual Try-On (FASHN-VTON) — Future Integration](#outfit-swap--virtual-try-on-fashn-vton--future-integration)
8. [Identity Verification](#identity-verification)
9. [Known Tuning Values](#known-tuning-values)
10. [Licensing](#licensing)
11. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

Machine Witchcraft is a headless, multi-stage image generation pipeline combining:

- **Prompt Generation**: Local Ollama running Gemma 4 (uncensored LLM, no content restrictions)
- **Image Generation**: Flux.1-dev running on a rented RunPod GPU pod via ComfyUI
- **Post-Processing**: Optional upscaling (RealESRGAN) or detail synthesis (Magnific AI)

### Hardware Setup

- **Local Mac** (M5 Pro, 48GB, no local NVIDIA GPU): Runs Ollama prompt generation only
- **RunPod Pod** (RTX PRO 4500 Blackwell, 32GB VRAM): Runs ComfyUI + Flux.1-dev + LoRA stacking + pose control + detail refinement
- **Persistent Storage**: Network volume mounted at `/workspace` on the pod — survives pod stop/terminate

### Key Python Entry Points

| File | Purpose |
|------|---------|
| `generate_from_json.py` | CLI: submit one job from a JSON config to ComfyUI |
| `enrich_prompt.py` | Interactive chat: iterate on the `prompt` field with Gemma 4, then accept & write to config |
| `agent/workflow_graph.py` | Pure graph functions: compose LoRAs, ControlNet, detail regions into the ComfyUI DAG |
| `agent/image.py` | `FluxBackend.generate()`: orchestrate upload / submit / wait / download |
| `agent/comfy.py` | `ComfyUIClient`: low-level HTTP API for ComfyUI's REST endpoints |
| `agent/models.py` | Pydantic schemas: `FluxJobSpec`, `LoraSpec`, `ControlNetSpec`, `DetailRegionSpec` |

### Workflow Templates

- **`configs/flux_api_pod.json`** ← Use THIS. ComfyUI workflow template matching the RunPod pod's model filenames (`flux1-dev-fp8.safetensors`, ComfyUI-bundled `FLUX.1-dev-ControlNet-Union-Pro.safetensors`, Impact-Pack `FaceDetailer`).
- **`configs/flux_api.json`** ← Stale local-dev template with full-precision model names that will 400-error against the pod. Do not use.

---

## Environment Setup

### Prerequisites — Verify These First

```bash
# Python 3.11+
python3 --version

# Ollama (local prompt generation)
ollama --version

# Cloud GPU access (RunPod or JarvisLabs)
# Spin up instance via https://www.runpod.io before any generation job
```

### 1. Install Python Dependencies (Local Mac)

```bash
cd /Users/raygoel/machine-witchcraft
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify Ollama is Running (Local Mac)

```bash
# Gemma 4 model should be preloaded
ollama list | grep gemma

# If not pulled yet:
ollama pull huihui_ai/gemma-4-abliterated:26b
```

### 3. Set Environment Variables

```bash
# For local dev (Mac):
# COMFYUI_URL defaults to http://localhost:8188 if unset
# (but this project has no local ComfyUI, so it MUST be overridden)

# For pod submission: reach ComfyUI through an SSH tunnel to the pod (see
# tools/start_comfy_relay.sh), so it stays bound to 127.0.0.1 on the pod:
export COMFYUI_URL=http://127.0.0.1:8188
```

> **Deprecated and unsafe: the public RunPod proxy URL**
> (`https://<POD_ID>-8188.proxy.runpod.net`, used by the older examples
> below). It exposes an unauthenticated ComfyUI (arbitrary workflow
> execution, file read/write via the API) to anyone who learns or guesses the
> pod id. The Phase 1 network posture is: only 22/tcp exposed, ComfyUI bound
> to 127.0.0.1 on the pod, reached only through an SSH tunnel. Wherever the
> examples below show the proxy hostname, substitute your tunnelled
> `http://127.0.0.1:8188`. `<POD_ID>` is a placeholder; never commit a real
> pod id.

---

## RunPod Pod Lifecycle

### Current Active Pod

| Property | Value |
|----------|-------|
| **Pod ID** | `<POD_ID>` (placeholder; look it up with the RunPod CLI/API) |
| **Pod Name** | `machine-witchcraft-4` |
| **GPU** | NVIDIA RTX PRO 4500 Blackwell (32GB VRAM) |
| **Data Center** | EU-RO-1 |
| **Cost** | $0.72/hour while RUNNING |
| **Image** | `runpod/comfyui:1.4.7-cuda13.0` |
| **ComfyUI Root** | `/workspace/runpod-slim/ComfyUI` (on persistent volume) |
| **ComfyUI Output** | `/workspace/output/` |
| **Proxy URL** | `https://<POD_ID>-8188.proxy.runpod.net` (deprecated, unsafe: prefer the SSH tunnel) |

### Network Volume (Persistent Storage)

- **Volume ID**: `2gu480bbnj`
- **Mount Point**: `/workspace`
- **Survives**: Pod stop/terminate (data persists)
- **Does NOT Survive**: The container filesystem OUTSIDE `/workspace` is ephemeral and wiped on cold start

### SSH Access

⚠️ **CRITICAL**: SSH port and host change on EVERY pod restart.

1. **Get fresh connection details** from the RunPod dashboard (pod's own SSH info)
2. **Connect**:
   ```bash
   ssh -i ~/.ssh/runpod_witchcraft -p <PORT> root@<HOST>
   ```

### Checking if ComfyUI is Up

```bash
curl -s -o /dev/null -w "%{http_code}" https://<POD_ID>-8188.proxy.runpod.net/system_stats

# Output: 200 = up and ready, anything else = down or unreachable
```

### Starting/Restarting ComfyUI on the Pod

⚠️ **CRITICAL GOTCHA #1 — `python` vs `python3`**

An interactive SSH session's `python` command often resolves to nothing even though the pod has Python installed. **Always use `python3` explicitly.**

```bash
ssh -i ~/.ssh/runpod_witchcraft -p <PORT> root@<HOST>

cd /workspace/runpod-slim/ComfyUI

# Kill any existing ComfyUI process (if restarting)
pkill -f "python3 main.py"

# Start ComfyUI in the background (survives SSH session close)
setsid nohup python3 main.py --listen 0.0.0.0 --port 8188 --enable-cors-header > /workspace/comfyui.log 2>&1 < /dev/null &

# Verify startup
sleep 10
curl -s https://<POD_ID>-8188.proxy.runpod.net/system_stats | head -20

# Check logs if it's not up yet
tail -50 /workspace/comfyui.log
```

The `setsid nohup ... < /dev/null &` combination is load-bearing: a plain `&` alone does NOT survive the SSH session closing in this environment.

### Post-Restart Dependency Check

⚠️ **CRITICAL GOTCHA #2 — Missing Python packages after container restart**

A full pod stop/start (not just killing/restarting the ComfyUI process) wipes all system Python site-packages installed OUTSIDE `/workspace`. Any packages installed via `python3 -m pip install X` directly are lost — they are not on the persistent volume.

**After any fresh pod start, before assuming custom nodes work, check the ComfyUI startup log for `IMPORT FAILED` lines.**

**Known required packages** (NOT part of the base image, must be reinstalled):

```bash
ssh -i ~/.ssh/runpod_witchcraft -p <PORT> root@<HOST>

# Install missing packages for Impact-Pack (FaceDetailer, UltralyticsDetectorProvider, etc.)
python3 -m pip install ultralytics scikit-image dill piexif segment_anything

# Do NOT install Impact-Pack's own requirements.txt wholesale
# It pulls in a conflicting sam2 git package that breaks torch versioning
```

**If FaceDetailer is failing silently**, check the startup log:

```bash
tail -100 /workspace/comfyui.log | grep -i "import failed\|facedetailer"
```

A render job will 400-error with "Node 'FaceDetailer' not found" if `segment_anything` is missing — the error message doesn't mention the root cause, only that the node didn't register.

### Verifying a Specific Custom Node Loaded

```bash
# Query ComfyUI's object_info endpoint for a node class
curl -s https://<POD_ID>-8188.proxy.runpod.net/object_info/FaceDetailer | jq .

# Empty {} response = NOT registered (check startup log)
# Non-empty schema = loaded and ready
```

### Useful Custom Node Names to Know

These are the nodes wired into the production Flux workflow:

| Node | Purpose | Module |
|------|---------|--------|
| `FaceDetailer` | Face + hand detail refinement pass | Impact-Pack |
| `UltralyticsDetectorProvider` | YOLOv8 face/hand detection | Impact-Pack subpack |
| `CLIPSeg` | Text-prompted body region segmentation (future: clothing removal) | ComfyUI-CLIPSeg |
| `DetailDaemonSamplerNode` | Sigma-based skin texture detail enhancement (tested, not yet wired) | ComfyUI-Detail-Daemon |
| `FashnVtonLoader` / `FashnVtonInference` | Local virtual try-on / outfit swap (Section 7) | ComfyUI-FASHN-VTON |
| `MaskToSEGS` | Convert arbitrary mask (e.g., from CLIPSeg) to SEGS format (future) | Impact-Pack |

---

## Running a Single Generation Job

### Basic Command

```bash
cd /Users/raygoel/machine-witchcraft

# Set the pod's ComfyUI URL
export COMFYUI_URL=https://<POD_ID>-8188.proxy.runpod.net

# Submit a job from a config JSON
.venv/bin/python generate_from_json.py \
  --config prompt.json \
  --workflow configs/flux_api_pod.json
```

**IMPORTANT**: Always pass `--workflow configs/flux_api_pod.json` explicitly. The default template has stale model names.

### What Happens

1. Reads `prompt.json` (job configuration)
2. Resolves the character (loads `characters/persona_1.json`)
3. Builds LoRA stack: `lora_name` (main body) + `extra_loras` (anatomy/skin) + `face_loras` (face-only pass)
4. Uploads any ControlNet reference images
5. Builds the ComfyUI workflow DAG (applies LoRAs, ControlNet, detail regions)
6. Submits to ComfyUI via REST API
7. Waits for job completion
8. Downloads the PNG to `output/<uuid>.png`
9. Writes a sidecar JSON with resolved parameters (`output/<uuid>.json`)

### Output Files

```bash
ls -lh output/

# For each job:
# output/<uuid>.png       — the generated image
# output/<uuid>.json      — metadata: prompt, seed, loras applied, character_id
```

### Monitoring Progress

```bash
# Watch the output directory
watch -n 5 'ls -lh output/ | tail -5'

# Or check ComfyUI's queue directly
curl -s https://<POD_ID>-8188.proxy.runpod.net/queue | jq .
```

### Understanding Job Config Fields

A job config (e.g., `prompt.json`) is plain JSON with these fields:

| Field | Type | Purpose | Example |
|-------|------|---------|---------|
| `character_id` | string | Which character to generate | `"persona_1"` |
| `prompt` | string | **The actual image description sent to Flux** (see Guardrails) | `"a woman wearing..."` |
| `lora_name` | string | Main identity LoRA (filename in `/models/loras/`) | `"saree_lora.safetensors"` |
| `lora_strength` | float | LoRA weight [0.0 - 2.0]. Default 1.0 (see Section 9) | `0.9` |
| `extra_loras` | array | Additional anatomy/texture LoRAs stacked on top (see docstring below) | See prompt.json for structure |
| `face_loras` | array | **Separate LoRA stack applied ONLY to the FaceDetailer face-refinement pass** (decoupled from body) | See prompt.json |
| `width` | int | Output width in pixels (default 1024) | `768` |
| `height` | int | Output height in pixels (default 1024) | `1152` |
| `steps` | int | Diffusion sampling steps (default 20) | `20` |
| `cfg` | float | Classifier-free guidance scale (default 3.5) | `3.55` |
| `detailer_denoise` | float | Face/hand detailer intensity [0.0 - 1.0] (default 0.4) | `0.4` |
| `seed` | int | Random seed for reproducibility (generated if omitted) | `554433` |
| `controlnet` | object | Optional pose control (see below) | `{}` |
| `detail_regions` | array | Optional bounding-box detail inpaint passes | `[]` |
| `outfit` | string | **Fallback context only** — ignored if `prompt` is set. Used by the prompt model for context | `"a saree..."` |
| `accessories` | string | Fallback context only (jewelry, worn items) | `"gold bangles..."` |
| `tattoos` | string | Fallback context only (tattoos and placement) | `"mandala tattoo..."` |
| `physique` | string | Fallback context only (body type, proportions) | `"curvy, mature..."` |
| `pose` | string | Fallback context only (body position) — NOT for ControlNet poses | `"standing"` |
| `expression` | string | Fallback context only (facial expression) | `"smiling"` |
| `setting` | string | Fallback context only (location, background) | `"riverbank..."` |
| `mood` | string | Fallback context only (lighting, atmosphere) | `"golden hour..."` |
| `camera` | string | Fallback context only (framing, angle) | `"full body, shallow DOF"` |

#### Extra LoRAs (Anatomy / Texture Stacking)

```json
"extra_loras": [
  {
    "lora_name": "realistic_armpit_stubble_flux.safetensors",
    "lora_strength": 0.4
  },
  {
    "lora_name": "real_skin_texture_flux.safetensors",
    "lora_strength": 0.45
  }
]
```

These are applied **in order** after the main `lora_name`, building a cumulative LoRA stack. They are typically content/capability LoRAs (skin texture, anatomy details, clothing styles) independent of character identity.

#### Face LoRAs (Decoupled Face Pass)

```json
"face_loras": [
  {
    "lora_name": "saree_lora.safetensors",
    "lora_strength": 0.9
  }
]
```

This is a **separate LoRA stack** applied ONLY during the FaceDetailer face-refinement pass, decoupled from the `lora_name` and `extra_loras` that feed the main body generation. Reason: Heavy anatomy LoRAs were observed to dilute facial identity fidelity when the face pass shared the same loaded model. Keeping the face on a separate, lighter (or identity-focused) LoRA stack protects facial identity. See Section 9 for current tuning.

#### ControlNet for Pose-Guided Generation

```json
"controlnet": {
  "control_net_name": "FLUX.1-dev-ControlNet-Union-Pro.safetensors",
  "image_path": "training/poses/some_good_poses/sgp-1.0/1_openpose.png",
  "union_type": "pose",
  "strength": 0.75
}
```

- `control_net_name`: Checkpoint filename in ComfyUI's `/models/controlnet/` directory.
- `image_path`: Local path to the skeleton PNG. **Resolved relative to the config file's parent directory** (not CWD) — a job config should be relocatable and runnable from anywhere.
- `union_type`: The control mode for the Union-Pro checkpoint (e.g., `"pose"` for skeleton guidance). See Section 6 for how to choose skeleton images.
- `strength`: Conditioning intensity [0.0 - 2.0]. Default 0.75 (empirically sound, do not change lightly).

#### ⚠️ CRITICAL: Pose-Neutral Prompts When Using ControlNet

When a job uses `controlnet` for pose guidance, **the `prompt` text MUST NOT describe body position or physical actions**:

**❌ DO NOT include:**
- "she leans forward"
- "reclines on the couch"
- "reaches toward the camera"
- "gravity pulls the fabric open"

**✓ CORRECT pattern:**
- Write ONE pose-neutral baseline prompt covering only what's true regardless of pose: garment, jewelry, skin texture, identity markers, setting, camera style.
- NEVER rewrite it when switching ControlNet poses.
- Only change the `seed` and `controlnet.image_path` between pose variations.

**Why:** ControlNet already fully specifies body position from its skeleton image. Restating pose in text (a) wastes token budget, (b) risks a text/skeleton mismatch, (c) was directly observed to cause content regressions (a phrase intended for one garment layer was generalized by Flux to the entire outfit, producing near-total unintended nudity when combined with a reclining pose). This is a validated pattern from this session's debugging.

---

## Writing and Revising Prompts with Gemma 4

### Interactive Chat Loop

```bash
cd /Users/raygoel/machine-witchcraft

# Start a conversation with Gemma 4 to build/refine a prompt
python3 enrich_prompt.py --config prompt.json

# Optional: seed the first message (instead of typing interactively)
python3 enrich_prompt.py --config prompt.json --text "she is wearing a red dress, sitting by a window"
```

### In-Chat Commands

| Command | Action |
|---------|--------|
| `/accept` or `/apply` or `/use` | Accept the model's last reply, run guardrails (see below), write to `prompt` field in config, exit |
| `/quit` or `/exit` | Exit without writing anything |
| `/force` | Bypass all guardrails and write immediately (use only if guardrails are stuck) |

### Guardrails (Run on Each `/accept`)

Three validators run in order. Each can retry with Gemma 4 up to 3 times. If all 3 retries fail, nothing is written and you can `/accept` again or `/force` to bypass.

#### Guardrail 1: Skin Texture Avoid-List

Rejects overly plastic/airbrushed language. Examples of rejected terms:
- "flawless skin"
- "porcelain complexion"
- "smooth, unblemished"
- "silicone breasts"

**Retry behavior**: Names the violating term(s) to the model and asks for a rewrite.

#### Guardrail 2: Token Count Check

Flux.1 operates best below ~512 tokens (T5-XXL training distribution ceiling). The real ComfyUI pod truncates at `max_length=99999999` (no hard cutoff), but quality degrades measurably past ~512.

**Retry behavior**: Asks the model to trim without losing core content.

#### Guardrail 3: Field Coverage Heuristic

Flags when the rewritten prose seems to have dropped critical content from the config's `outfit`, `physique`, `accessories`, etc. fields. This is a coarse heuristic, not precise — a high-precision check would require semantic similarity scoring.

**Retry behavior**: Names the dropped field(s) and asks the model to ensure they're present.

### Example Workflow

```
$ python3 enrich_prompt.py --config prompt.json --text "she is by a river"

[Gemma 4 responds with a florid 3-paragraph prose description]

User: /accept

[Guardrails run...]

[If a guardrail fails] 
Guardrail 2 rejected: "silicone" not permitted. Retrying with Gemma 4...

[Gemma 4 regenerates without the rejected term]

User: /accept

[All guardrails pass]

✓ Wrote prompt to prompt.json
```

---

## Choosing Pose References from ControlNet Skeletons

### Available Pose Libraries

| Directory | Count | Notes |
|-----------|-------|-------|
| `training/poses/some_good_poses/sgp-1.0/` | 10 poses | Curated, known-good single-person poses (filenames: `{N}_openpose.png`) |
| `training/poses/lewd_poses_aio/selected/` | ~20 poses | Hand-curated subset from a larger 155-pack OpenPose collection (Civitai model 157187) |

**Future reference**: If you need more poses from the original "Poses Bundle AIO Collection" (155 total, free Civitai download), search Civitai for model ID `157187`. The full bundle is ~5.6GB and includes both SFW and NSFW poses.

### Reading an OpenPose Skeleton PNG

Skeleton PNGs are colored line/dot renderings (not photos). Here's what to look for:

#### Multi-Person vs. Single-Person

Look for **head clusters and torso/limb skeletons**:

- **Single person**: One head cluster + one torso + two arm + two leg chains = valid for single-persona render
- **Two or more heads**: Multiple separate skeleton chains = couple/group pose, **unusable** for single-persona render (was a real mistake made this session with pose "90")

#### Face Direction: Front-Facing vs. Turned-Away

Look at the **small colored dots near the head** (facial keypoints):

- **Front-facing** (use for visible facial expressions):
  - Two ear-points (colored dots, usually magenta/pink) roughly symmetric on either side of the head cluster
  - Neck line runs straight UP into the CENTER of the head cluster
  - Eyes, nose, mouth dots form a front-facing layout

- **Turned-away/profile** (face NOT visible to camera):
  - Only one ear-point visible (or both bunched to one side)
  - Neck line enters the head cluster OFF-CENTER from one side
  - Facial keypoints asymmetric or bunched on one side

**Validated outcome**: Pose "76" had asymmetric facial keypoints and its render indeed came back facing away from camera.

### Before Rendering with a Pose: Checklist

1. Open the skeleton PNG in an image viewer
2. **Check for multi-person**: Count head clusters. If > 1, skip this pose.
3. **Check face direction**: Look at ear-point symmetry. If asymmetric and off-center neck, expect turned-away render.
4. **Consider composition**: Does the pose fit your intended shot (full body, seated, reclining, etc.)?

---

## Outfit Swap / Virtual Try-On (FASHN-VTON) — Future Integration

⚠️ **NOT YET WIRED INTO `generate_from_json.py`**

### Current Status

The `ComfyUI-FASHN-VTON` custom node is installed on the pod and fully functional. A standalone test was run this session via hand-built ComfyUI graph submission, but no `--mode` flag or `outfit_swap` pipeline exists yet in the main entry point.

### What It Does

Local model (no cloud API, no LLM interpretation). Takes a person image + a garment image and outputs a try-on composite.

### Node Chain (Conceptual)

```
LoadImage (person) + LoadImage (garment)
    ↓
FashnVtonLoader
    ↓
FashnVtonInference
    (inputs: pipeline, person_image, garment_image, garment_photo_type, category, steps, cfg, seed)
    ↓
SaveImage
```

### Node Parameters

- `garment_photo_type`: `"model"` (worn on a model) or `"flat-lay"` (lay-flat garment photo)
- `category`: `"tops"` or `"bottoms"` or `"one-pieces"`
- `steps`: Sampling iterations (default 20)
- `cfg`: Classifier-free guidance (typical 7.5)
- `seed`: Reproducible variation

### To Use Today (Manual API Call)

```python
from agent.comfy import ComfyUIClient
from agent.models import FluxJobSpec

client = ComfyUIClient()

# Build a workflow graph manually with FashnVtonLoader + FashnVtonInference
# (See ComfyUI's web UI for node output format, or inspect a prior API dump)

workflow = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "person.png"}},
    "2": {"class_type": "LoadImage", "inputs": {"image": "garment.png"}},
    "3": {"class_type": "FashnVtonLoader", "inputs": {}},
    "4": {
        "class_type": "FashnVtonInference",
        "inputs": {
            "pipeline": ["3", 0],
            "person_image": ["1", 0],
            "garment_image": ["2", 0],
            "garment_photo_type": "model",
            "category": "tops",
            "steps": 20,
            "cfg": 7.5,
            "seed": 12345
        }
    },
    "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0]}}
}

prompt_id = await client.submit(workflow)
outputs = await client.wait(prompt_id)
```

### Future: Planned Integration

A two-mode pipeline is planned:
- `--mode generate` → current Flux path (default)
- `--mode garment_swap` → FASHN-VTON path

This requires:
1. A new config field: `garment_image_path` and `garment_photo_type`
2. Updates to `generate_from_json.py` to route to FASHN-VTON backend instead of FluxBackend

---

## Identity Verification

### Standalone Identity Check (Not Integrated into Pipeline)

An optional post-generation verification step using face embeddings. This was developed this session but exists as a standalone script, not baked into the render loop.

### How It Works

1. **Generate a candidate render** from your job config (see Section 4)
2. **Compare its face embedding** against a canonical reference image
3. **Score the match**: cosine similarity of face embeddings

### Embedding Model

Uses `insightface`'s `FaceAnalysis` (`buffalo_l` set):
- **Face Detector**: SCRFD-10G
- **Embedding Model**: ArcFace `w600k_r50`
- **Metric**: Cosine similarity on L2-normalized face vectors

### Install

```bash
cd /Users/raygoel/machine-witchcraft
source .venv/bin/activate

pip install insightface onnxruntime
```

### Usage Pattern

```python
from insightface.app import FaceAnalysis

# Initialize (one-time, ~2-3 seconds)
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

# Get embeddings
def get_face_embedding(image_path):
    """Extract face embedding from image."""
    img = cv2.imread(str(image_path))
    faces = app.get(img)
    if not faces:
        raise ValueError(f"No face detected in {image_path}")
    return faces[0].embedding / np.linalg.norm(faces[0].embedding)  # L2-normalize

# Compare
ref_embedding = get_face_embedding("output/05f1cd7a-22d6-4cb6-962a-23d33feac394.png")
candidate_embedding = get_face_embedding("output/<new-uuid>.png")
score = np.dot(ref_embedding, candidate_embedding)
print(f"Identity match score: {score:.3f}")
```

### Thresholds (Empirically Established)

| Score Range | Judgment | Confidence |
|------------|----------|------------|
| ≥ 0.32 | **SAME identity** | High |
| 0.20 - 0.32 | **UNCERTAIN** | Medium — visual check recommended |
| ≤ 0.20 | **DIFFERENT identity** | High |

**Important caveat**: This metric and human visual judgment were observed to disagree at the threshold boundary at least once this session (a render scored 0.332, technically SAME, but a human called it "considerably different"). Treat this as a useful signal, not a ground-truth substitute for actually looking at the image.

### Canonical Reference Image for persona_1

```
output/05f1cd7a-22d6-4cb6-962a-23d33feac394.png
(1024×1024 PNG, generated 2026-09-15, matches characters/persona_1.json)
```

Use this path in embedding comparisons for persona_1 identity validation.

---

## Known Tuning Values

Current optimal settings locked into `prompt.json` for persona_1:

### Main Identity LoRA

```json
"lora_name": "saree_lora.safetensors",
"lora_strength": 0.9
```

- **Strength 0.9** (not 1.0) was discovered to balance identity fidelity with garment/jewelry rendering
- Higher strength → stronger identity adherence BUT risks loss of intended garment details (model falls back to generic/nude)
- Lower strength → fades identity but sometimes helps garment rendering come through
- **Validated pattern**: LoRA was trained on images of the character in specific garments; strength directly affects both facial AND garment fidelity in tandem

### Face-Only LoRA Stack (Decoupled)

```json
"face_loras": [
  {
    "lora_name": "saree_lora.safetensors",
    "lora_strength": 0.9
  }
]
```

- Reuses the main LoRA at same strength for the separate face-refinement pass
- This decoupling protects facial identity from being diluted by heavy anatomy LoRAs
- But the face is still sensitive to main `lora_strength` changes — if you lower the main LoRA, facial identity still drifts

### Extra LoRAs (Anatomy / Skin Texture)

```json
"extra_loras": [
  {"lora_name": "realistic_armpit_stubble_flux.safetensors", "lora_strength": 0.4},
  {"lora_name": "real_skin_texture_flux.safetensors", "lora_strength": 0.45},
  {"lora_name": "natural_breasts_flux.safetensors", "lora_strength": 0.45},
  {"lora_name": "detailed_imperfect_skin_flux.safetensors", "lora_strength": 0.5}
]
```

- Stacked **after** the main identity LoRA
- Each adds a capability: stubble, skin texture, anatomy, skin detail
- Order matters — each LoRA feeds the next
- Cumulative effect: lower individual strengths (0.4-0.5) avoid overwhelming the identity LoRA

### Output Resolution & Aspect Ratio

```json
"width": 768,
"height": 1152
```

- **Aspect ratio**: 2:3 (portrait orientation, ~1.5:1)
- **Resolution**: 768×1152 is roughly 0.88M pixels (comfortable for FaceDetailer detail passes)
- ⚠️ When using ControlNet: ComfyUI center-crops the reference skeleton PNG to match this aspect ratio. Mismatch silently crops the skeleton's head/feet. Always set width/height to match the skeleton image's aspect ratio, or carefully frame your skeleton to accept the crop.

---

## Licensing

### ⚠️ CRITICAL — Legal Blocking Issue for Commercial Use

**FLUX.1 [dev] License**: Non-commercial by default.

The model weights (`flux1-dev-fp8.safetensors`) are licensed by Black Forest Labs under a **non-commercial license**. Any commercial use is prohibited without a separate paid commercial license agreement.

### Commercial License Required For

- Selling generated outputs
- Using outputs in paid work or business operations
- Any business use beyond personal/research/hobby

### Commercial License Tiers

Available from Black Forest Labs (tiers: Builder/Platform/Professional/Enterprise). Exact pricing is gated behind `https://dashboard.bfl.ai/licensing` — requires account creation and contacting sales.

### Action Items

**Before pursuing any commercial output model** (e.g., "brands request personas, we build images"), resolve the FLUX license separately. This is independent of any pipeline feature and a blocking business decision, not a future nice-to-have.

---

## Troubleshooting

### ComfyUI Not Reachable

**Symptom**: `curl https://<POD_ID>-8188.proxy.runpod.net/system_stats` returns connection refused or timeout.

**Likely Cause**: ComfyUI process not running or pod is down.

**Fix**:
1. Check pod status in RunPod dashboard — is the pod in RUNNING state?
2. If pod is stopped, start it via dashboard
3. SSH into pod and check process: `ps aux | grep python3 | grep main.py`
4. If not running, follow "Starting/Restarting ComfyUI" in Section 3
5. Wait 10-15 seconds, then retest curl

### Custom Node Import Failure (FaceDetailer)

**Symptom**: Render jobs 400-error with "Node 'FaceDetailer' not found" or "Node 'UltralyticsDetectorProvider' not found".

**Likely Cause**: Missing Python packages after pod restart (see Section 3 Gotcha #2).

**Fix**:
1. SSH into pod
2. Check startup log: `tail -100 /workspace/comfyui.log | grep -i "import failed"`
3. Install missing packages:
   ```bash
   python3 -m pip install ultralytics scikit-image dill piexif segment_anything
   ```
4. Restart ComfyUI: `pkill -f "python3 main.py"` then restart per Section 3
5. Re-test: `curl https://<POD_ID>-8188.proxy.runpod.net/object_info/FaceDetailer | jq .`

### CUDA Out of Memory (OOM)

**Symptom**: ComfyUI logs show "CUDA out of memory" or job hangs/times out.

**Likely Cause**: Resolution too high for the FaceDetailer detail-pass samplers, or too many detail regions stacked.

**Fix**:
1. Reduce output resolution in job config: try 768×1024 or smaller
2. Reduce detail-region `steps` (default 20) to 10-15
3. Limit detail-regions to 1-2 max (each costs a full extra sampler pass)
4. Verify pod has 32GB VRAM: `nvidia-smi` on pod should show RTX PRO 4500 Blackwell

### ControlNet Pose Seems Wrong

**Symptom**: Render ignores the skeleton pose or produces a different pose than the reference PNG shows.

**Likely Cause**: Aspect ratio mismatch or pose-description conflict in prompt (see Section 4).

**Checks**:
1. Verify job config width/height matches the skeleton PNG's aspect ratio
2. Verify the `prompt` field does NOT describe body position (see Section 4 guardrail)
3. Verify the skeleton PNG is a valid single-person pose (see Section 6)
4. Test with a simpler prompt (no pose language) to isolate the issue

### Prompt Guardrail Stuck in Retry Loop

**Symptom**: `enrich_prompt.py` keeps retrying the same guardrail without progress.

**Fix**:
```
User: /force
```

This bypasses guardrails and writes immediately. Use only if a guardrail is genuinely stuck (e.g., Ollama is slow or unavailable, or the guardrail is too strict for legitimate content).

### Pod SSH Connection Refused

**Symptom**: `ssh: connect to host ... port ...: Connection refused`

**Likely Cause**: SSH port/host stale. RunPod changes these on every restart.

**Fix**:
1. Go to RunPod dashboard
2. Find the pod in your list
3. Click the pod to open details
4. Scroll to "SSH" section and copy the fresh connection string
5. Use the new port/host: `ssh -i ~/.ssh/runpod_witchcraft -p <NEW_PORT> root@<NEW_HOST>`

### Prompt Too Long (Exceeds Token Ceiling)

**Symptom**: `enrich_prompt.py` rejects your accepted prompt because it's > 512 tokens.

**Why**: Flux.1 operates best below ~512 tokens (T5-XXL training ceiling). Longer prompts degrade adherence.

**Fix**:
1. `/accept` again at the retry prompt
2. The model will regenerate a shorter version
3. Focus on identity, garment, and key details only (drop excessive adjectives)

---

## Quick Reference: Command Cheatsheet

```bash
# Setup (one-time)
cd /Users/raygoel/machine-witchcraft
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Before every job submission
export COMFYUI_URL=https://<POD_ID>-8188.proxy.runpod.net
curl -s https://<POD_ID>-8188.proxy.runpod.net/system_stats | jq .  # verify pod is up

# Generate one image
.venv/bin/python generate_from_json.py \
  --config prompt.json \
  --workflow configs/flux_api_pod.json

# Iterate on the prompt with Gemma 4
python3 enrich_prompt.py --config prompt.json

# Monitor output
watch -n 5 'ls -lh output/ | tail -5'

# Check identity (optional)
python3 -c "
from insightface.app import FaceAnalysis
import numpy as np
import cv2

app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

def emb(p):
    img = cv2.imread(p)
    faces = app.get(img)
    return faces[0].embedding / np.linalg.norm(faces[0].embedding)

ref = emb('output/05f1cd7a-22d6-4cb6-962a-23d33feac394.png')
cand = emb('output/<uuid>.png')
print(f'Score: {np.dot(ref, cand):.3f}')
"
```

---

## Document Revision History

| Date | Change |
|------|--------|
| 2026-09-18 | Initial operator's guide compiled from session logs |

