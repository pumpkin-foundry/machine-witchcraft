# Machine Witchcraft: Purpose-Built Pipeline Agent Design

**Status:** Design  
**Author:** pumpkinhelmet  
**Date:** 2026-06-23  
**Reviewed by:** [pending]  
**Last Updated:** 2026-06-23

---

## Overview

Machine Witchcraft is a purpose-built **local pipeline operator agent** — not a general coding assistant. It operates a headless bulk image generation pipeline with character consistency through LoRA adapters. The agent runs a ReAct loop locally via Ollama, manages character profiles and job history in SQLite, and operates a Textual TUI interface with four persistent panels: Chat/Agent Log, Job Monitor, Character Profiles, and Output Gallery.

The agent is **operationally distinct** from codebase development. Claude Code (Sonnet via Claude API) handles all Machine Witchcraft codebase edits; the agent operates the pipeline at runtime.

## Background

### Problem Statement

High-tactile creative workflows (character art generation, asset production, style iteration) require:

1. **Rapid prompt iteration** with consistent character representation
2. **Parallel job submission** to GPU infrastructure (local or cloud)
3. **Session persistence** — remembering character profiles, seed banks, successful workflows across days
4. **Hands-free operation** while GPU jobs run — no manual monitoring or queueing

Existing tools (web dashboards, CLI submission, Aider) require manual intervention at each step. A purpose-built agent eliminates context-switching and decision fatigue.

### Current State

- **Local hardware:** MacBook Pro (Mac17,8), Apple M5 Pro. No NVIDIA GPU. Confirmed specs:

  | Field | Value |
  |-------|-------|
  | Machine | MacBook Pro (Mac17,8) |
  | Chip | Apple M5 Pro |
  | CPU cores | 18 (6 Super + 12 Performance) |
  | GPU cores | 20 (Metal 4) — higher-end M5 Pro config |
  | Memory | 48GB unified memory (CPU + GPU share same pool) |
  | OS | macOS 26.3.1 |

  The 20-core GPU (vs. the base M5 Pro's 14 cores) directly determines Ollama Metal inference throughput.
- **Model stack:** Ollama running `dolphin-mixtral:8x7b` (26GB, unrestricted, for prompt generation), `qwen2.5-coder:14b` (9GB, fallback), `nomic-embed-text` (274MB, embeddings). `llama3.3:70b` is **DELETED** — not merely rejected, but actually removed from the system after a confirmed OOM crash on the 48GB machine.
- **Config files:** Model param presets live in `configs/`. They are still named `enchantress-*.md` on disk; renaming them to `machine-witchcraft-*.md` is a **Day 1 implementation task**.
- **Inference path:** Open WebUI is installed but **bypassed** — the Ollama API is used directly for all inference. Model params are defined in the config files and applied **programmatically** (via the Ollama API `options` object); there is no manual UI intervention.
- **Codebase state:** CLAUDE.md and project config files exist. htmp_runner.py is the orchestration layer. Docker setup for remote GPU.
- **Pipeline:** ComfyUI + Flux 1 [dev] + Real-ESRGAN (built-in) + optional Magnific AI (premium).

### Why This Design

**Memory constraint (40GB ceiling):** Dolphin-mixtral + any other large model = out-of-memory crash. The agent must enforce model unloading before loading dolphin-mixtral. This is a hard runtime constraint, not optional.

**Local-first inference:** Ollama provides sub-second model switching with persistent keep_alive. No API rate limiting, no subscription cost beyond local electricity. Ideal for iteration-heavy workflows.

**Character consistency requires multiple layers:** LoRA (primary), IP-Adapter (reference-time, optional), character profile in memory (prompt injection), seed bank (reproduction). Single-layer approaches (LoRA alone) produce drift.

**Magnific economics:** At 50+ images/month, Magnific ($39/month) beats cost-per-image. Below that, Real-ESRGAN (free, same GPU) is sufficient.

---

## Goals

- **Build a purpose-built operator agent** that runs the Machine Witchcraft pipeline without coder intervention
- **Implement character consistency** via LoRA + in-memory profile injection
- **Enforce the 40GB memory ceiling** at runtime, preventing crashes from model conflicts
- **Provide hands-free job monitoring** via a TUI with real-time queue status
- **Persist session state** (character profiles, job history, decisions) across restarts via SQLite + embeddings
- **Support optional premium enhancement** (Magnific) while keeping free path (Real-ESRGAN) operational
- **Use local inference exclusively for runtime** — Sonnet API only for codebase development, never for agent decisions

## Non-Goals

- **General coding assistant:** This agent operates the pipeline; it does not generate or review code for the Machine Witchcraft codebase itself (Claude Code handles that).
- **Multi-user or cloud-native operation:** Single-machine operator only. No API server, no distributed job queue (v1).
- **UI framework choice:** Textual is the TUI framework. No web dashboard in v1.
- **Arbitrarily large model support:** If a model requires >40GB, it is out of scope. Qwen3.6:35b is rejected for this reason. Llama3.3:70b is deleted — confirmed OOM crash on 48GB M5 Pro (42.5GB model, no headroom for context).

---

## Design

### 1. System Architecture

Three-layer stack:

```
┌─────────────────────────────────────────────────────┐
│              Textual TUI Interface                  │
│  [Chat Panel] [Job Monitor] [Profiles] [Gallery]    │
└────────────────────┬────────────────────────────────┘
                     │
┌─────────────────────▼────────────────────────────────┐
│            Agent Core (ReAct Loop)                  │
│  ┌──────────────────────────────────────────────┐   │
│  │ • Tool Router (dispatch to Ollama / API)     │   │
│  │ • Model Router (load/unload models safely)  │   │
│  │ • Memory System (SQLite + embeddings)        │   │
│  │ • Session State (current character, history) │   │
│  └──────────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────────┘
                     │
┌─────────────────────▼────────────────────────────────┐
│           Integration Layer                         │
│  • Ollama API (local models)                        │
│  • ComfyUI HTTP API (job submission)               │
│  • Real-ESRGAN (free upscale)                      │
│  • Magnific AI (premium upscale)                    │
│  • Anthropic API (Sonnet, dev only)                │
└─────────────────────────────────────────────────────┘
```

### 2. Model Stack and Configuration

#### Model Roles

| Role | Model | Size | Context | Keep-Alive | Notes |
|------|-------|------|---------|-----------|-------|
| Image prompt generation | `dolphin-mixtral:8x7b` | 26GB | 32K | 1h | Unrestricted, no safety filters, creatively flexible |
| Lightweight pipeline ops | `qwen2.5-coder:14b` | 9GB | 32K | 1h | Fast fallback for non-creative tasks |
| Semantic memory retrieval | `nomic-embed-text` | 274MB | — | 10m | Embed user messages, retrieve similar memories |

#### Hard Constraint: Memory Ceiling

**Apple M5 Pro (20-core GPU, Metal 4) has 48GB unified memory (CPU + GPU shared pool).** Ollama allocates GPU VRAM directly from this pool.

**Rule:** Dolphin-mixtral (26GB) must run **alone**. Never load alongside qwen3.6:35b, Llama3.3:70b, or any other large model. Combined size must not exceed 40GB (leaving 8GB for OS + Python runtime + agent context).

**Enforcement:** Before any model load, agent calls `ollama ps`, sums loaded model memory, and invokes `ollama stop <model_name>` on conflicting models if combined size exceeds 40GB. This is verified at runtime before every inference call.

**Rejected models:** Llama3.3:70b (42.5GB, confirmed OOM), Qwen3.6:35b, Deepseek:27b.

#### Model Configuration — Programmatic Parameters

Config files are the source of truth. Agent reads them at startup and passes all parameters to every Ollama API request via the `options` object.

**Location:** `/Users/raygoel/machine-witchcraft/configs/`

**Prompter Config** (`machine-witchcraft-prompter.md` — image prompt generation):
```yaml
model: dolphin-mixtral:8x7b
role: "Generate POSITIVE/NEGATIVE prompts for image generation"
note: "Params tuned for explicit image prompt generation — higher temperature/top_k for anatomical vocabulary coverage"

options:
  temperature: 0.95
  top_k: 80
  top_p: 0.97
  min_p: 0.01
  repeat_penalty: 1.0
  frequency_penalty: 0.0
  presence_penalty: 0.0
  num_ctx: 32768
  num_gpu: 20
  keep_alive: "3600s"
  seed: 42
```

**Planner Config** (`machine-witchcraft-planner.md` — decision/planning tasks):
```yaml
model: dolphin-mixtral:8x7b
role: "Plan prompt iteration strategy, analyze character consistency"

options:
  temperature: 0.3
  top_k: 40
  top_p: 0.9
  min_p: 0.05
  repeat_penalty: 1.1
  frequency_penalty: 0.1
  presence_penalty: 0.1
  num_ctx: 32768
  num_gpu: 20
  keep_alive: "3600s"
  seed: 42
```

**Implementation:** `models/config_loader.py` reads config files at agent startup, parses YAML, and returns a dict of `options` per model. Every Ollama API call includes these options:

```python
import requests

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "dolphin-mixtral:8x7b",
        "prompt": user_message,
        "options": config["dolphin_prompter"]["options"],  # All params loaded from config
        "stream": False,
    }
)
```

No Open WebUI. No manual sliders. Parameters are versioned in Git.

### 3. Tool Layer

#### Pipeline Operation Tools

**`generate_prompt(character_id, scene_description)`**
- Loads character profile from SQLite (physical descriptors, lighting prefs, pose style)
- Injects descriptors into system prompt: "Describe this character: [height, hair, build, skin tone, style...]"
- Calls `dolphin-mixtral:8x7b` with prompter config
- Returns JSON: `{ "POSITIVE": "...", "NEGATIVE": "...", "SEED": 42, "NOTES": "..." }`
- Records decision to SQLite for session history

**`submit_job(job_spec)`**
- **Asset sync:** Before submission, calls `AssetSyncManager.sync_lora()` to upload local LoRA to ComfyUI if not already synced
  - Hashes local LoRA file (SHA256)
  - Queries SQLite `asset_sync` table for existing remote path
  - If not synced: POSTs to ComfyUI `/upload/model` endpoint (multipart form) with `.safetensors` file
  - Stores `remote_path` in `asset_sync` manifest
  - Returns `remote_lora_path` for job submission
- Takes job spec JSON: `{ character_id, scene, positive, negative, seed, resolution, steps }`
- Backend fetches `CharacterProfile` from SQLite using `character_id` to retrieve local `lora_path`
- Backend calls `AssetSyncManager.sync_lora(lora_path)` to get `remote_lora_path`, then assigns it to `job_spec.remote_lora_path`
- Builds full ComfyUI workflow JSON (nodes, connections, parameter overrides)
- POSTs to ComfyUI HTTP API endpoint with `remote_lora_path` (not local path)
- Returns `job_id` (UUID)
- Records job to SQLite with timestamp
- **After completion:** Calls `download_outputs()` to fetch generated images back to Mac (see below)

**`job_status(job_id)`**
- Polls ComfyUI queue via HTTP GET
- Returns: `{ status: "queued|processing|completed|failed", progress: 0-100 }`
- Updates job history in SQLite
- **On completion (status="completed"):**
  - Calls `download_outputs(job_id)` via AssetSyncManager to fetch images from ComfyUI back to local `output/{job_id}/`
  - Updates `jobs.output_paths` with local paths
  - Gallery panel then reads local paths only

**`list_loras()`**
- Scans `training/output/` directory for `.safetensors` files
- Returns list: `[{ name: "machine-witch_r32", path: "/...", size_gb: 1.2 }, ...]`
- Caches in memory, refreshes on demand

**`enhance_image(image_path, mode)`**
- `mode="realesrgan"` (default): Runs Real-ESRGAN inside ComfyUI, same GPU session, ~$0 cost, outputs `{image}_realesrgan.png`
- `mode="magnific"` (premium): Calls Magnific AI API if `MAGNIFIC_ENABLED=true` in `.env`, outputs `{image}_magnific.png`
- Fallback: If Magnific API fails or not enabled, automatically downgrade to Real-ESRGAN
- Always preserves raw render alongside enhanced output

#### Asset Synchronization Tool

**`AssetSyncManager`** — Manages LoRA upload and output download to/from remote ComfyUI
- **Before every job submission (LoRA upload via rsync over SSH):**
  1. Hash local LoRA file: `sha256sum(lora_path)` → `lora_hash`
  2. Query SQLite `asset_sync` table: `SELECT remote_path FROM asset_sync WHERE lora_hash = ?`
  3. If found: return cached `remote_path` (skip upload)
  4. If not found:
     - Rsync LoRA to RunPod via SSH: `rsync -avz -e "ssh -p <RUNPOD_SSH_PORT>" <local_lora_path> root@<RUNPOD_HOST>:/workspace/ComfyUI/models/loras/`
     - Set `remote_path = "/workspace/ComfyUI/models/loras/{lora_filename}.safetensors"`
     - Insert into `asset_sync`: `(lora_hash, local_path, remote_path, synced_at)`
     - Return `remote_path`
  - **SSH credentials:** `RUNPOD_HOST` and `RUNPOD_SSH_PORT` from `.env` (discovered and set per-session by CloudManager when pod boots; IP changes each boot)

- **After job completion (output download via ComfyUI HTTP):**
  1. Poll ComfyUI `/history/{prompt_id}` to list output file references
  2. For each output file:
     - Fetch via `GET /view?filename={name}&subfolder=output&type=output` as binary
     - Save to local `output/{job_id}/{filename}`
  3. Update SQLite `jobs.output_paths` with local paths only after all downloads confirmed
  4. Return list of local paths
  
- **Dependencies:** `httpx.AsyncClient` for async HTTP download; SQLite `asset_sync` table for manifest. LoRA upload uses `asyncio.create_subprocess_exec` for rsync over SSH (rsync is an external binary with native SSH client).

**Rationale:** LoRA upload via rsync over SSH provides v1 simplicity for one-off pod rental. Output download remains ComfyUI HTTP (`/history` + `/view` endpoints) for efficiency. Future option: S3/R2 intermediary for more robust cloud-provider portability if SSH access becomes unreliable.

#### Memory Safety Tool

**`check_memory_before_load(model_name, target_memory_gb)`**
- Calls `ollama ps` and parses loaded models
- Calculates total VRAM: `sum(model_size) + target_memory_gb`
- If total > 40GB: Calls `ollama stop <conflicting_model>` for each model until total ≤ 40GB
- Returns `{ safe: True, unloaded: [...] }` or `{ safe: False, reason: "..." }`
- Aborts model load if unload fails

**Called automatically before:**
- `ollama run dolphin-mixtral:...` (prompt generation)
- `ollama run dolphin-mixtral:...` (planning tasks)
- Any first-time model load in a session

### 4. Memory System

Dual-layer persistence: structured (SQLite) + semantic (embeddings).

#### SQLite Schema

```sql
-- Character profiles
CREATE TABLE characters (
    character_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    lora_path TEXT,
    physical_descriptors TEXT,  -- Height, hair, build, skin, style
    lighting_preference TEXT,
    pose_style TEXT,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
);

-- Job history
CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY,
    character_id TEXT REFERENCES characters(character_id),
    scene_description TEXT,
    positive_prompt TEXT,
    negative_prompt TEXT,
    seed INTEGER,
    resolution TEXT,  -- e.g. "2048x2048"
    steps INTEGER,
    comfyui_job_id TEXT,
    status TEXT,  -- queued, processing, completed, failed
    output_paths TEXT,  -- JSON list of LOCAL file paths (e.g., /Users/.../output/job-id/image.png)
    submitted_at TIMESTAMP,
    completed_at TIMESTAMP
);

-- Asset synchronization manifest (LoRA rsync over SSH tracking)
-- Caches local-to-remote LoRA paths to avoid redundant rsync uploads
CREATE TABLE asset_sync (
    lora_hash TEXT PRIMARY KEY,
    local_path TEXT NOT NULL,
    remote_path TEXT NOT NULL,  -- e.g., "/workspace/ComfyUI/models/loras/character_r32.safetensors"
    synced_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Best seeds per character (for reproduction)
CREATE TABLE seed_bank (
    character_id TEXT REFERENCES characters(character_id),
    seed INTEGER,
    generation_count INTEGER,
    avg_likeness_score REAL,  -- Subjective 0-10
    notes TEXT,
    created_at TIMESTAMP
);

-- Session decisions
CREATE TABLE session_decisions (
    decision_id TEXT PRIMARY KEY,
    session_id TEXT,
    decision_type TEXT,  -- "character_selection", "prompt_refinement", etc.
    content TEXT,  -- Full decision description
    reasoning TEXT,
    created_at TIMESTAMP
);

-- Model router state
CREATE TABLE model_state (
    model_name TEXT PRIMARY KEY,
    last_loaded_at TIMESTAMP,
    keep_alive_until TIMESTAMP,
    total_tokens_processed INTEGER
);
```

#### Embedding-Based Semantic Memory

- **Embedding model:** `nomic-embed-text` via Ollama (274MB, local, free)
- **At each turn:**
  1. Embed user message (50-100ms)
  2. Query SQLite for top-K similar session decisions and job history entries
  3. Inject summaries into agent context
  4. Example: "You previously generated a prompt for machine-witch with seed 7134 that was praised. Scene: 'outdoors, moody lighting'. Consider reusing that seed range."

- **Overhead:** Embedding → retrieval ~100-150ms per turn. Total agent latency <500ms for most operations (inference dominates).

#### Session Persistence

On exit: Agent serializes session summary (open character, recent jobs, key decisions) to SQLite as structured record.

On startup: Agent loads last session from SQLite, displays summary, and offers to resume or start fresh.

### 5. Data Contracts (Pydantic)

All data flowing between agent components uses Pydantic models. This enforces schema at runtime, self-documents service boundaries, and catches integration bugs before they reach the GPU.

```python
from pydantic import BaseModel, UUID4
from pathlib import Path
from typing import Literal
from datetime import datetime


# --- Ollama layer ---

class OllamaOptions(BaseModel):
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repeat_penalty: float
    frequency_penalty: float
    presence_penalty: float
    num_ctx: int
    num_gpu: int
    keep_alive: str
    seed: int

class OllamaRequest(BaseModel):
    model: str
    prompt: str
    system: str
    options: OllamaOptions
    stream: bool = False

class OllamaResponse(BaseModel):
    model: str
    response: str
    done: bool
    eval_count: int
    eval_duration: int  # nanoseconds


# --- Prompt generation ---

class PromptOutput(BaseModel):
    positive: str
    negative: str
    seed: int
    notes: str
    character_id: str
    generated_at: datetime


# --- Character profiles ---

class CharacterProfile(BaseModel):
    character_id: str
    physical_descriptors: dict[str, str]  # e.g. {"face": "...", "body": "...", "hair": "..."}
    lora_path: Path  # Local path to .safetensors file on Mac
    remote_lora_path: str | None = None  # Remote path on ComfyUI server after sync (e.g., "/models/loras/character_r32.safetensors")
    lora_strength: float = 0.85
    seed_bank: list[int]
    reference_image_path: Path | None = None  # for IP-Adapter
    created_at: datetime
    updated_at: datetime


# --- Job spec ---

class Region(BaseModel):
    label: str
    mask_coords: tuple[int, int, int, int]  # x1, y1, x2, y2

class Resolution(BaseModel):
    width: int
    height: int

class PostProcessConfig(BaseModel):
    mode: Literal["realesrgan", "magnific"] = "realesrgan"
    magnific_preset: str = "texture_enhance_v2"

class JobSpec(BaseModel):
    job_id: UUID4
    character_id: str
    remote_lora_path: str | None = None  # Remote path on ComfyUI server (populated by AssetSyncManager.sync_lora())
    lora_strength: float = 0.85
    prompt: PromptOutput
    regions: list[Region]
    resolution: Resolution
    seed: int
    steps: int = 28
    cfg: float = 3.5
    post_process: PostProcessConfig


# --- Enhancement ---

class EnhancementRequest(BaseModel):
    image_path: Path
    job_id: UUID4
    mode: Literal["realesrgan", "magnific"]

class EnhancementResult(BaseModel):
    job_id: UUID4
    original_path: Path
    enhanced_path: Path
    mode: Literal["realesrgan", "magnific"]
    completed_at: datetime


# --- Memory ---

class MemoryRecord(BaseModel):
    id: int | None = None
    character_id: str | None = None
    content: str
    embedding: list[float] | None = None
    record_type: Literal["decision", "job", "profile", "session"]
    created_at: datetime
```

All Pydantic models live in `agent/models/`. Tools return typed models, not raw dicts. The OllamaRequest model is constructed from config_loader.py output, ensuring params are validated before every inference call. JobSpec.model_dump() serialises directly to the ComfyUI API payload format.

### 6. Character Consistency System

Consistency via **four complementary mechanisms**:

1. **LoRA Adapter (Primary)** — Trained on 25-30 reference images per character. Bakes face/body identity into model weights. Required for any consistent output. Most critical layer.

2. **IP-Adapter (Optional)** — Passes reference image at generation time as guidance signal on top of LoRA. Adds 5-15% generation time (~5-10s per image), requires ~1.5GB extra VRAM. Free (no additional rental cost if using paid compute). Useful for style matching or pose guidance.

3. **Character Profile in Memory (SQLite + Prompt Injection)** — Physical descriptors (height, hair color, build, skin tone, outfit details, style keywords) stored per character. `generate_prompt()` injects descriptors into every dolphin-mixtral call: "For this character [descriptors], generate a POSITIVE prompt for the scene: [user scene]". Prevents prompt drift across sessions.

4. **Seed Bank (Reproduction)** — Best seeds stored per character with notes and likeness scores. Reused as starting points for consistency. `generate_prompt()` can optionally seed generation with a known-good seed from the bank, then add variations.

**Content Note:** Safety checker is disabled in ComfyUI. Dolphin-mixtral is fully unrestricted. Pipeline supports explicit content generation without filters.

**Critical TODO:** LoRA training datasets must include explicit reference images for consistent anatomy across generations. Clothed-only training sets will not reliably generalize anatomy — base model knowledge fills gaps, causing drift. This is a training-time constraint, not runtime.

### 7. Enhancement Pipeline

Two paths, user-selectable:

**Default (Free):** Real-ESRGAN
- Runs inside ComfyUI as a post-process node
- Operates on the same GPU session (no extra cost, no queue wait)
- Output: `{image}_realesrgan.png`
- Quality: Good for fine detail, slight sharpening artifacts possible

**Premium (Subscriber):** Magnific AI
- External API call via `https://api.magnific.ai/...`
- Requires active Magnific subscription (~$39/month for 2,500 credits, ~$0.20-0.40/image at scale)
- Only triggered if `MAGNIFIC_ENABLED=true` in `.env` and `MAGNIFIC_API_KEY` is set
- Output: `{image}_magnific.png`
- Quality: Superior texture detail and lighting realism

**Fallback behavior:** If Magnific API fails or token limit exceeded, automatically fall back to Real-ESRGAN without aborting the job. Raw render is never discarded.

**Economics:** Magnific ROI threshold is ~50 images/month. Below that, Real-ESRGAN is sufficient and saves $39/month.

### 8. TUI Layout (Textual)

Four-panel interface, all in a single window:

```
┌──────────────────────────┬──────────────────────────┐
│                          │                          │
│   Chat / Agent Log       │   Job Monitor            │
│   [ReAct reasoning]      │   [Status: queue/proc]   │
│                          │                          │
│   > generate prompt      │   JOB-001 ✅ 2026-06-23  │
│   dolphin: POSITIVE=...  │   JOB-002 ⏳ 34% / 82s  │
│   > submit job           │   JOB-003 ⏸ [queue]     │
│   comfyui: submitted     │   JOB-004 ❌ [failed]    │
│                          │                          │
├──────────────────────────┼──────────────────────────┤
│                          │                          │
│   Character Profiles     │   Output Gallery         │
│   ▶ machine-witch ✅     │   [ASCII preview grid]   │
│     LoRA: ...r32.ckpt    │   Last 5 renders:        │
│     [View Profile]       │   [IMG-1] [IMG-2] [IMG-3]│
│   ▶ hero-knight 🔶       │   [IMG-4] [IMG-5]        │
│     LoRA: [pending]      │                          │
│   [+ Create New]         │   [Scroll: U/D arrows]   │
│                          │                          │
└──────────────────────────┴──────────────────────────┘

Keyboard Navigation:
  Tab         → Cycle between panels
  G           → Generate prompt (Chat panel focus)
  S           → Submit job
  M           → Switch model (show menu: prompter/planner/qwen)
  C           → View/edit character (Profiles panel)
  V           → View full image (Gallery panel → fullscreen)
  Q           → Quit (confirm prompt)
```

**Implementation:** Textual library (Python TUI framework). Each panel is a separate `Container` widget. Chat panel includes an input box (editable) and output window (scrollable). Job Monitor is a live-updating table pulling from SQLite every 2s. Gallery is ASCII-art grid of image previews.

**Single process** — no tmux or external terminal required. Works inside tmux optionally, but standalone is primary.

### 9. ReAct Agent Loop

Pseudocode:

```
while True:
    # 1. Get user input (from TUI chat box)
    user_input = tui.chat_panel.get_input()
    
    # 2. Embed and retrieve memories
    embedding = embed_with_nomic(user_input)
    relevant_memories = db.query_similar_decisions(embedding, top_k=5)
    context = f"Memories: {relevant_memories}\nUser: {user_input}"
    
    # 3. LLM reasoning (choose model and config)
    if is_creative_task(user_input):  # generate prompt, scene description
        model = "dolphin-mixtral:8x7b"
        config = load_config("machine-witchcraft-prompter.md")
    else:  # planning, analysis
        model = "dolphin-mixtral:8x7b"  # Use prompter for all for simplicity; planner as fallback
        config = load_config("machine-witchcraft-planner.md")
    
    check_memory_before_load(model, target_memory_gb=26)
    response = ollama.generate(
        model=model,
        prompt=context,
        options=config["options"]
    )
    
    # 4. Parse response for tool calls
    tool_calls = parse_tool_calls(response)
    
    for tool_call in tool_calls:
        if tool_call.name == "generate_prompt":
            result = generate_prompt(tool_call.args["character_id"], tool_call.args["scene"])
            response += f"\nGenerated POSITIVE: {result['POSITIVE']}"
        
        elif tool_call.name == "submit_job":
            # Asset sync: upload LoRA to ComfyUI if needed
            job_spec = tool_call.args["job_spec"]
            profile = db.get_character_profile(job_spec.character_id)
            remote_lora_path = await asset_sync_manager.sync_lora(profile.lora_path)
            job_spec.remote_lora_path = remote_lora_path
            
            # Submit job with remote paths
            result = submit_job(job_spec)
            tui.job_monitor.add_job(result["job_id"])
            
            # After job completes, download outputs back to Mac
            # (job_status polling will trigger download_outputs() when status='completed')
        
        elif tool_call.name == "job_status":
            result = job_status(tool_call.args["job_id"])
            tui.job_monitor.update_job(result)
        
        # ... etc for all tools
    
    # 5. Update TUI
    tui.chat_panel.append(response)
    tui.render()
```

### 10. Model Router Implementation

Core logic in `agent/router.py`:

```python
class ModelRouter:
    def __init__(self, config_dir):
        self.configs = {
            "prompter": load_config(f"{config_dir}/machine-witchcraft-prompter.md"),
            "planner": load_config(f"{config_dir}/machine-witchcraft-planner.md"),
        }
        self.current_model = None
    
    def route_and_load(self, task_type: str) -> dict:
        """
        task_type: "prompt_generation" | "planning" | "fallback"
        Returns: {"model": "dolphin-mixtral:8x7b", "options": {...}}
        """
        if task_type == "prompt_generation":
            target = "prompter"
        elif task_type == "planning":
            target = "planner"
        else:
            target = "planner"  # Default
        
        config = self.configs[target]
        model_name = config["model"]
        
        # Enforce memory ceiling
        check_memory_before_load(model_name, target_memory_gb=26)
        
        # Load model (Ollama keep_alive prevents unload between calls)
        self.current_model = model_name
        
        return config
    
    def get_options(self) -> dict:
        """Return current model options for API call"""
        return self.configs[self.current_model]["options"]
```

---

## Alternatives Considered

### 1. Extend Aider Instead of Building New Agent

**Rejected.** Aider's agent loop is opinionated and tightly coupled to codebase development (file editing, Git integration). Rewiring it for pipeline operation (job submission, monitoring, gallery) would require forking and maintaining significant custom logic. Building a purpose-built agent is cleaner.

### 2. Use LangGraph or smolagents Framework

**Rejected.** Both are designed primarily for cloud models (OpenAI, Anthropic API). Local model quirks (Ollama restart behavior, keep_alive semantics, memory conflicts) cause friction. A custom ReAct loop gives full control over model switching and memory safety.

### 3. Use Sonnet API as Agent Backend

**Rejected for runtime operation.** API cost on top of $20/month Claude subscription. Local inference (Ollama) is zero-cost and sufficient for pipeline operations. Sonnet retained exclusively for codebase development via Claude Code.

### 4. Use Llama3.3:70b for Planning Tasks

**Deleted — confirmed OOM crash verified in session.** 42.5GB + Dolphin 26GB = 68.5GB, exceeds 40GB ceiling. Testing confirms `ollama run llama3.3:70b` returns resource error on 48GB M5 Pro. Even alone, 42.5GB leaves only 5.6GB for OS/Python, causing swap thrashing.

### 5. Make Magnific AI the Default Enhancer

**Rejected.** $39/month minimum subscription kills economics for low-volume use (under 50 images/month). Real-ESRGAN is free, runs on existing GPU session, and produces acceptable output for production runs. Magnific is opt-in for premium users.

### 6. Use Web Dashboard Instead of TUI

**Rejected for v1.** Web stack (Flask, React, async queue) adds deployment complexity. TUI is single-process, no external services, runs in the same terminal as agent logs. Desktop-friendly. Web dashboard deferred to v2 if agent is deployed multi-user.

---

## Session Decision Log

*Full record of decisions made during the design brainstorming session (2026-06-23)*

| Decision | What We Chose | What We Rejected | Why |
|----------|---------------|------------------|-----|
| Agent type | Purpose-built pipeline operator | General coding assistant (Claude Code clone) | Local models can't match Sonnet for coding quality; pipeline operations are well-suited to local inference |
| Codebase development tool | Claude Code (Sonnet, $20/mo subscription) | Local Sonnet API calls | API billing is separate from subscription; Claude Code subscription covers development at no extra cost |
| Primary prompt model | dolphin-mixtral:8x7b | Any censored model | Pipeline requires unrestricted explicit content generation; censored models refuse or degrade output |
| Planning/reasoning model | None (not needed for v1) | llama3.3:70b, qwen3.6:35b-a3b | llama3.3:70b confirmed OOM (42.5GB on 48GB system — crash verified in session). qwen3.6 not needed given agent scope is pipeline ops, not reasoning |
| Coder model | qwen2.5-coder:14b (lightweight fallback) | devstral:24b, qwen3-coder:30b-a3b | devstral would push combined memory to 40GB; qwen3-coder:30b-a3b tag does not exist on Ollama hub |
| Agent framework | Custom Python (no framework) | Aider extension, smolagents, LangGraph | Frameworks are designed for cloud models; local model quirks cause friction. Aider's loop is opinionated and hard to rewire |
| TUI framework | Textual | tmux panel splitting | Textual is a Python-native UI framework — single process, no shell multiplexer dependency. tmux is optional for surrounding workflow |
| Image enhancement | Real-ESRGAN (default, free) + Magnific (premium) | Magnific as default | Magnific requires $39/month subscription. Economics only make sense at 50+ images/month. Real-ESRGAN runs free on same GPU session |
| GPU for image generation | RunPod/JarvisLabs rental (~$0.34/hr RTX 4090) | Local GPU | M5 Pro has no NVIDIA GPU. Unified memory (CPU+GPU shared 48GB pool) cannot run Flux 1 [dev] at production resolution |
| Character consistency approach | LoRA + IP-Adapter + character profile injection + seed bank | LoRA alone | LoRA alone produces cross-seed drift. IP-Adapter adds reference image conditioning at generation time. Profile injection ensures dolphin-mixtral uses consistent physical descriptors every session |
| Prompter params | Tuned for explicit content (temp 0.95, top_k 80, top_p 0.97, min_p 0.01, all penalties OFF) | Default/conservative params | Explicit image prompt generation requires broad anatomical vocabulary (low-frequency tokens) and intentional descriptor repetition — penalties must be disabled |
| ComfyUI safety checker | Disabled by default | Enabled | Pipeline targets explicit content generation. Safety checker blocks required output |
| LoRA Upload Mechanism | rsync over SSH (not ComfyUI HTTP or S3/R2) | ComfyUI native API, S3/R2 | ComfyUI native API has no /upload/model endpoint. S3/R2 adds 3 moving parts (bucket, IAM keys, RunPod pull). rsync is one command over SSH that RunPod already exposes. asyncio.create_subprocess_exec keeps it non-blocking. S3/R2 is a future option if SSH access becomes unreliable. |
| Project name | Machine Witchcraft | Enchantress / HTMP | Rebrand decided during session. Config files to be renamed during implementation |
| Data contracts | Pydantic models between all service boundaries | Plain dicts / untyped JSON | Pydantic enforces schema at runtime, self-documents interfaces, catches integration bugs early across Ollama/ComfyUI/memory/TUI boundaries |

---

## Open Questions

- **[RESOLVED] Asset sync — LoRA upload mechanism:** Rsync over SSH (not ComfyUI `POST /upload/model` — this endpoint does not exist in the native ComfyUI API). LoRA files are uploaded via `rsync -avz` to RunPod at `/workspace/ComfyUI/models/loras/`. Output download remains ComfyUI HTTP (`/history` + `/view` endpoints). AssetSyncManager hashes local LoRA and maintains SQLite `asset_sync` manifest to avoid redundant rsync uploads. Chosen for v1 simplicity with one-off pod rental. Future option: S3/R2 intermediary if SSH access becomes unreliable on cloud provider. Implementation: `agent/tools/asset_sync.py` (AssetSyncManager class).

- **[ ] Review loop temp file collisions:** `/tmp/mw_*.json` filenames are hardcoded — concurrent review loops will clobber each other. Fix: parameterize filenames with commit hash or UUID (e.g., `/tmp/mw_request_<commit_hash>.json`).

- **[ ] Flux Kontext maturity:** Evaluate `flux-kontext-dev` when open weights are released. Enables native reference conditioning, potentially replacing IP-Adapter entirely.

- **[ ] Job queue backend for v1:** Decide between:
  - Filesystem (JSON files in `jobs/queue/`, simplest, single-machine only)
  - Redis (more robust, requires separate service, premature for v1)
  - Recommendation: Filesystem for v1, Redis migration if needed

- **[ ] Magnific rate limits:** Confirm API rate limits for batch workloads (e.g., 20 images in 1 hour) if subscriber tier is enabled.

- **[ ] LoRA training dataset sourcing:** Explicit reference images required for consistent anatomy. Determine sourcing strategy (user-provided vs. dataset library).

- **[ ] Future local planning models:** If Sonnet API access is added later, evaluate `qwen3.6:35b-a3b` or `devstral:24b` as candidates for planning tasks (rejected for v1 due to size).

- **[ ] Concurrent inference:** Can dolphin-mixtral run in parallel with ComfyUI job processing? (Likely yes, but needs testing on memory ceiling.)

---

## Appendix: File Structure

```
machine-witchcraft/
├── CLAUDE.md                           ← Project instructions
├── witchcraft.py                       ← TUI entry point
├── agent/
│   ├── __init__.py
│   ├── loop.py                         ← ReAct loop, main agent logic
│   ├── router.py                       ← Model + tool router
│   ├── memory.py                       ← SQLite + embedding layer
│   └── tools/
│       ├── __init__.py
│       ├── pipeline.py                 ← generate_prompt, submit_job, job_status, list_loras
│       ├── enhance.py                  ← enhance_image (Real-ESRGAN + Magnific)
│       ├── asset_sync.py               ← AssetSyncManager (LoRA upload, output download)
│       └── safety.py                   ← check_memory_before_load
├── tui/
│   ├── __init__.py
│   ├── app.py                          ← Textual app definition
│   └── panels/
│       ├── __init__.py
│       ├── chat.py                     ← Chat input + agent output
│       ├── jobs.py                     ← Job monitor table
│       ├── characters.py               ← Character profiles list
│       └── gallery.py                  ← Output gallery grid
├── models/
│   ├── __init__.py
│   └── config_loader.py                ← Reads configs/, returns options dicts
├── configs/
│   ├── machine-witchcraft-prompter.md  ← Prompter model params (YAML)
│   └── machine-witchcraft-planner.md   ← Planner model params (YAML)
├── jobs/
│   ├── example_job.json                ← Example job spec
│   └── queue/                          ← Queued jobs (v1: filesystem)
├── training/
│   ├── train.py                        ← LoRA training script (separate from agent)
│   ├── configs/
│   ├── datasets/
│   └── output/
├── output/                             ← Generated images (gitignored)
├── logs/
│   └── agent.log                       ← Agent session logs
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-06-23-machine-witchcraft-agent-design.md ← This doc
├── docker-compose.yml                  ← Local ComfyUI + GPU (remote setup)
├── Dockerfile
├── .env.example
├── requirements.txt                    ← Python dependencies
└── .gitignore                          ← Excludes output/, logs/, .env
```

## Appendix: Cost Model (Example: 5 images, 2048×2048, 28 steps, Flux 1 [dev])

| Component | Cost | Notes |
|-----------|------|-------|
| RunPod RTX 4090 (~20 min session) | $0.05–0.25 | If using cloud fallback (Fal.ai/JarvisLabs) |
| Real-ESRGAN enhancement (5 images) | $0 | Runs on same GPU session |
| Magnific enhancement (5 images) | ~$1.00 amortised / $39 first month | Only if enabled and subscribed |
| Dolphin-mixtral prompt generation | $0 | Local via Ollama |
| Claude Code development (monthly) | $20 | Amortised across all projects |
| **Total per 5-image batch** | **$0 (local)** or **$0.25–1.25 (cloud)** | |

**Magnific ROI:** Becomes cost-effective only above 50 images/month ($39/month ÷ 50 = $0.78/image). Below that, Real-ESRGAN is economically dominant.

## Appendix: Integration Checklist

Before v1 release:

- [ ] Ollama running with `dolphin-mixtral:8x7b`, `qwen2.5-coder:14b`, `nomic-embed-text` pulled
- [ ] Config files (`machine-witchcraft-prompter.md`, `machine-witchcraft-planner.md`) in `configs/`
- [ ] SQLite schema created and migrations tested
- [ ] `check_memory_before_load()` enforces 40GB ceiling and is tested under memory-pressure scenarios
- [ ] Textual TUI renders all four panels correctly in 80×24 and larger terminals
- [ ] `generate_prompt()` tool tested with 3+ character profiles
- [ ] `submit_job()` tool tested with ComfyUI HTTP API (local or cloud fallback)
- [ ] Job status polling (`job_status()`) verified across queued/processing/completed/failed states
- [ ] Real-ESRGAN enhance path tested
- [ ] Magnific enhance path tested (if enabled)
- [ ] Session persistence (SQLite writes and restores) tested across agent restart
- [ ] Embedding retrieval (top-K memory recall) tested for latency <150ms per turn
- [ ] Agent loop handles missing tools gracefully (fallback behavior, error messages)
- [ ] Documentation updated with startup instructions and troubleshooting

---

**Version History:**

| Version | Date | Author | Change |
|---------|------|--------|--------|
| 1.0 | 2026-06-23 | pumpkinhelmet | Initial design doc |
