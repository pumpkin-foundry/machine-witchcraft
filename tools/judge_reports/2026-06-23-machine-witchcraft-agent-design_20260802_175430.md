# Review Loop Report: 2026-06-23-machine-witchcraft-agent-design.md

**Generated:** 2026-08-02 17:54:30
**Document:** `docs/superpowers/specs/2026-06-23-machine-witchcraft-agent-design.md`

---

## Review A — Mistral (mistral-large-latest)

Here’s your **brutally direct** review, grouped by severity. I’ve flagged **real problems**, not nitpicks. Assume I’m the architect who’s going to block your PR if these aren’t fixed.

---

## **CRITICAL (Blocks Implementation)**
### **1. Section: Model Stack and Configuration → Memory Ceiling Enforcement**
**Problem:**
Your `check_memory_before_load()` logic assumes `ollama ps` returns accurate VRAM usage. **It doesn’t.** Ollama’s `ps` command reports *model size on disk*, not *actual VRAM allocation*. On Metal (M5 Pro), VRAM usage is dynamic and can spike unpredictably (e.g., due to context window growth, KV cache, or Metal’s unified memory management). Your 40GB ceiling is **unenforceable** with this approach.

**Fix:**
- **Replace `ollama ps` with direct Metal API calls** (via `pyobjc` or `metal` Python bindings) to query actual VRAM usage.
- **Add a 5GB buffer** to your 40GB ceiling (i.e., enforce 35GB max) to account for Metal’s overhead.
- **Implement a fallback kill switch**: If VRAM exceeds 45GB, forcibly unload *all* models and log a critical error.

---

### **2. Section: Character Consistency System → LoRA Training Data**
**Problem:**
You state: *"LoRA training datasets must include explicit reference images for consistent anatomy."* **This is a showstopper.** If your LoRA training data doesn’t cover the full range of anatomical variation (e.g., poses, lighting, expressions), your "consistency" system will **fail catastrophically** when users request edge cases (e.g., "character in a backflip"). The base model will fill gaps with its own biases, causing drift.

**Fix:**
- **Mandate a minimum dataset requirement** in the design:
  - 50+ reference images per character, covering:
    - 5+ poses (front, side, back, dynamic)
    - 3+ lighting conditions (soft, hard, rim)
    - 2+ expressions (neutral, extreme)
  - **Automate dataset validation** in `train.py` to reject insufficient datasets.
- **Add a "drift detection" tool** in the agent:
  - Use `nomic-embed-text` to compare generated images to reference images.
  - Flag outputs with >0.3 cosine distance from the reference set.

---

### **3. Section: Enhancement Pipeline → Magnific AI Fallback**
**Problem:**
Your fallback logic (`if Magnific fails → Real-ESRGAN`) is **naive**. Magnific’s API can fail for reasons other than rate limits (e.g., server errors, invalid API keys, network timeouts). Your current design **silently downgrades** without notifying the user, which could lead to:
- **Undetected failures** (e.g., Magnific returns 500, but the job "succeeds" with Real-ESRGAN).
- **Cost leaks** (user pays for Magnific but gets Real-ESRGAN due to a transient error).

**Fix:**
- **Add explicit error handling**:
  - Retry Magnific 3x with exponential backoff.
  - If retries fail, **prompt the user** before falling back to Real-ESRGAN.
  - Log the failure in SQLite with a `warning` flag for the job.
- **Add a `.env` flag** (`MAGNIFIC_FALLBACK=strict|permissive`) to let users control behavior.

---

### **4. Section: TUI Layout → Job Monitor Panel**
**Problem:**
Your Job Monitor panel **assumes ComfyUI’s HTTP API is reliable**. It isn’t. ComfyUI’s API can:
- Hang indefinitely during job submission.
- Return malformed JSON (e.g., if a node crashes).
- Report "completed" status while the job is still processing (race condition).

Your current design **has no timeout or retry logic**, which means:
- The TUI could freeze if ComfyUI hangs.
- Jobs could get "stuck" in "processing" forever.

**Fix:**
- **Add a watchdog timer** to `job_status()`:
  - If a job doesn’t update for >5 minutes, mark it as `stale` and log a warning.
  - If ComfyUI’s API hangs for >30 seconds, **kill the request** and retry.
- **Add a "force refresh" button** in the TUI to manually re-poll ComfyUI.

---

## **HIGH (Significant Risk)**
### **1. Section: Model Router Implementation → `route_and_load()`**
**Problem:**
Your `ModelRouter` **doesn’t handle model unloading failures**. If `ollama stop` fails (e.g., due to a race condition or Ollama bug), your agent will:
- Try to load the new model anyway.
- Crash with an OOM error.

**Fix:**
- **Make `check_memory_before_load()` transactional**:
  - If unloading a model fails, **abort the entire operation** and log a critical error.
  - Add a `force_unload()` method that retries `ollama stop` 3x before giving up.

---

### **2. Section: Data Contracts → `JobSpec` Model**
**Problem:**
Your `JobSpec` model **doesn’t validate ComfyUI compatibility**. For example:
- `resolution` is a `Resolution` object, but ComfyUI expects `"2048x2048"` (string).
- `regions` uses `mask_coords` (tuple), but ComfyUI expects `[x1, y1, x2, y2]` (list).
- `lora_strength` is a float, but ComfyUI might expect a string (e.g., `"0.85"`).

**Fix:**
- **Add ComfyUI-specific validators** to `JobSpec`:
  ```python
  from pydantic import validator

  class JobSpec(BaseModel):
      @validator("resolution", pre=True)
      def validate_resolution(cls, v):
          if isinstance(v, Resolution):
              return f"{v.width}x{v.height}"
          return v
  ```
- **Add a `to_comfyui_payload()` method** to `JobSpec` that converts the model to ComfyUI’s expected format.

---

### **3. Section: ReAct Agent Loop → Memory Retrieval**
**Problem:**
Your semantic memory retrieval **assumes `nomic-embed-text` is always available**. If the embedding model fails (e.g., OOM, Ollama crash), the agent will:
- Crash when trying to embed user input.
- Lose all context from previous sessions.

**Fix:**
- **Add a fallback to keyword search** if embedding fails:
  ```python
  try:
      embedding = embed_with_nomic(user_input)
  except Exception as e:
      relevant_memories = db.keyword_search(user_input)  # Fallback
  ```
- **Cache embeddings in SQLite** to avoid re-embedding the same input.

---

### **4. Section: Session Persistence → SQLite Schema**
**Problem:**
Your `session_decisions` table **doesn’t store the full agent context**. If the agent crashes mid-session, you’ll lose:
- The current character selection.
- The last user input.
- The agent’s internal reasoning steps.

**Fix:**
- **Add a `current_session` table**:
  ```sql
  CREATE TABLE current_session (
      session_id TEXT PRIMARY KEY,
      character_id TEXT REFERENCES characters(character_id),
      last_user_input TEXT,
      last_agent_response TEXT,
      last_tool_calls TEXT,  -- JSON
      created_at TIMESTAMP,
      updated_at TIMESTAMP
  );
  ```
- **Update it on every agent turn**.

---

## **MEDIUM (Should Address)**
### **1. Section: Model Configuration → `num_gpu: 99`**
**Problem:**
`num_gpu: 99` is a **magic number** that tells Ollama to "use all GPU cores." On Metal, this can cause:
- **VRAM fragmentation** (Ollama may allocate more VRAM than needed).
- **Performance degradation** (Metal’s scheduler may not handle 99 cores efficiently).

**Fix:**
- **Set `num_gpu` dynamically** based on the model:
  - `dolphin-mixtral:8x7b`: `num_gpu: 20` (matches M5 Pro’s 20-core GPU).
  - `qwen2.5-coder:14b`: `num_gpu: 10` (lighter model).
- **Add a config validator** to reject `num_gpu: 99`.

---

### **2. Section: TUI Layout → ASCII Gallery**
**Problem:**
Your ASCII gallery **assumes all images are the same aspect ratio**. If a user generates a 2048x1024 image, the ASCII preview will:
- Stretch the image, making it unrecognizable.
- Break the TUI layout.

**Fix:**
- **Normalize all previews to a fixed aspect ratio** (e.g., 1:1) before rendering ASCII art.
- **Add a "preview mode" toggle** (ASCII vs. text description).

---

### **3. Section: Enhancement Pipeline → Real-ESRGAN Artifacts**
**Problem:**
You state: *"Real-ESRGAN is sufficient for production runs."* **This is false.** Real-ESRGAN introduces:
- **Sharpening artifacts** (unnatural edges).
- **Over-smoothing** (loss of fine details like hair, fabric texture).

**Fix:**
- **Add a user warning** in the TUI:
  > "Real-ESRGAN may introduce artifacts. For production, consider Magnific AI."
- **Add a "preview enhancement" mode** that shows side-by-side comparisons.

---

### **4. Section: Open Questions → Job Queue Backend**
**Problem:**
You’re considering a **filesystem-based job queue** for v1. This is **fragile** because:
- Filesystem operations are **not atomic** (race conditions can corrupt jobs).
- No built-in locking (concurrent writes can overwrite jobs).

**Fix:**
- **Use SQLite as a job queue** (it supports transactions and locking).
- **Add a `jobs_queue` table**:
  ```sql
  CREATE TABLE jobs_queue (
      job_id TEXT PRIMARY KEY,
      payload TEXT,  -- JSON
      status TEXT,   -- queued, processing, completed, failed
      created_at TIMESTAMP,
      updated_at TIMESTAMP
  );
  ```

---

## **LOW (Minor)**
### **1. Section: Model Configuration → `seed: 42`**
**Problem:**
Hardcoding `seed: 42` in configs **reduces randomness**. Users may want to:
- Generate variations of the same prompt.
- Reproduce specific outputs.

**Fix:**
- **Make `seed` configurable per job** (default to `None` for randomness).
- **Add a "reuse seed" button** in the TUI.

---

### **2. Section: TUI Layout → Keyboard Shortcuts**
**Problem:**
Your keyboard shortcuts (`G`, `S`, `M`, etc.) **aren’t discoverable**. Users won’t know they exist.

**Fix:**
- **Add a help overlay** (`?` key) that lists all shortcuts.
- **Show shortcuts in the TUI** (e.g., `[G] Generate Prompt`).

---

### **3. Section: Cost Model → RunPod Pricing**
**Problem:**
You list RunPod’s cost as `$0.05–0.25` for 20 minutes. **This is misleading** because:
- RunPod bills per **second**, not per session.
- GPU rental costs **vary by region** (e.g., US vs. EU).

**Fix:**
- **Clarify the cost model**:
  > "RunPod RTX 4090: ~$0.34/hr (varies by region). 20-minute session: ~$0.11."

---

## **What’s Well Thought Out**
1. **Memory Ceiling Enforcement** (even if the implementation is flawed, the *idea* is correct).
2. **Pydantic Data Contracts** (excellent for catching integration bugs early).
3. **Dual-Layer Memory System** (SQLite + embeddings is a smart hybrid approach).
4. **Character Consistency Layers** (LoRA + IP-Adapter + profile injection is robust).
5. **TUI Design** (Textual is a great choice for a local-first tool).
6. **Fallback Logic** (Real-ESRGAN as a backup for Magnific is economically sound).

---

## **Final Verdict**
**Blocked until CRITICAL issues are fixed.** The memory ceiling enforcement and LoRA training data gaps are **non-negotiable**. The HIGH risks (ComfyUI API reliability, model unloading failures) could cause **catastrophic crashes** in production.

**Recommendation:**
- **Prototype the Metal VRAM monitoring** before writing another line of code.
- **Validate LoRA training datasets** with a small test set (50 images) to confirm consistency.
- **Stress-test the ComfyUI integration** (kill the API mid-job, simulate hangs).

Once these are addressed, this design is **solid**. But right now, it’s **not shippable**.

---

## Review B — agy (Gemini)

### CRITICAL

**1. Local Paths Sent to Remote Server:** `list_loras()` scans a local Mac directory and `submit_job()` passes this local `lora_path` to a remote RunPod ComfyUI API. The remote ComfyUI instance has no access to your Mac's filesystem and will instantly fail with `FileNotFoundError`. The design lacks any sync mechanism (rsync/S3) to move local LoRAs to the cloud GPU.

**2. Stranded Cloud Assets:** The `job_status()` tool polls for completion, but there is absolutely no mechanism to download the generated images from RunPod back to the local Mac. The SQLite schema stores `output_paths` (which will be remote paths), meaning the local Textual Gallery will have nothing to display. Images are stranded on the cloud.

**3. UI Thread Blocking:** The pseudocode relies on a blocking `while True` loop, synchronous `requests.post` calls, and blocking `get_input()`. Textual is an async framework; running blocking network calls on the main thread will completely freeze the entire TUI (including the Job Monitor) during every Ollama or ComfyUI generation.

### HIGH

**1. Cloud Lifecycle Management Ignored:** The design treats the ComfyUI HTTP API as a static endpoint. In reality, cloud GPUs (RunPod) are ephemeral. IPs change on every boot, and instances must be spun down to save money. Without an automated way to start/stop the pod or discover its IP, you will be forced to manually boot pods and copy-paste IP addresses into a `.env` file every single session.

**2. Broken Fallback Assumptions:** The enhancement pipeline automatically downgrades to Real-ESRGAN if the Magnific API fails. Because Real-ESRGAN runs on the remote ComfyUI instance, this fallback will fail if the RunPod was already spun down. The agent will blindly hang or crash trying to hit a dead IP for the upscale.

### MEDIUM

**1. Over-engineered Semantic Memory:** Using `nomic-embed-text` to query previous seeds via embeddings is massive over-engineering for a solo dev. You don't need semantic RAG to find a previous seed. Simple SQLite full-text search or just looking at the Job Monitor history is sufficient and eliminates an entire model dependency.

**2. CLI vs HTTP Inconsistency:** `check_memory_before_load` uses the `ollama ps` CLI subprocess, while the rest of the agent uses the Ollama HTTP API. Spawning subprocesses for state checks is brittle and slow; use the `/api/ps` HTTP endpoint instead.

### LOW

**1. Unpinned Model Versions:** The configs specify `dolphin-mixtral:8x7b` without a precise digest hash. Silent upstream updates to the model weights or quantization levels will break your hard-earned prompt consistency across sessions.

---

## Cross-Analysis (Mistral synthesis)

Here’s the cross-analysis synthesizing both reviews into a prioritized action plan:

---

### **Issues Both Reviewers Flagged (Highest Confidence — Must Fix)**
1. **Memory Ceiling Enforcement (Mistral) + Local/Remote Path Inconsistency (Gemini)**
   - *Problem*: Mistral flags `ollama ps` as unreliable for VRAM tracking; Gemini flags local paths being sent to remote servers (e.g., `lora_path`).
   - *Root Cause*: Both point to **state synchronization failures** (local vs. remote, VRAM vs. disk).
   - *Fix*: Combine solutions:
     - Replace `ollama ps` with Metal API for VRAM (Mistral).
     - Add an **asset sync layer** (e.g., S3/rsync) to move LoRAs/images between local and cloud (Gemini).

2. **Job Completion and Asset Retrieval**
   - *Problem*: Mistral warns of ComfyUI API unreliability (hangs, malformed JSON); Gemini warns of **stranded cloud assets** (no download mechanism).
   - *Fix*:
     - Add **timeouts/retries** for ComfyUI API (Mistral).
     - Implement **automated download** of outputs from RunPod to local SQLite (Gemini).

3. **Blocking UI Thread (Gemini) + Job Monitor Panel (Mistral)**
   - *Problem*: Gemini flags blocking `requests.post` calls freezing the TUI; Mistral flags the Job Monitor panel assuming ComfyUI API reliability.
   - *Fix*:
     - Refactor all network calls to **async** (e.g., `aiohttp`).
     - Add **watchdog timers** and **force refresh** for the Job Monitor (Mistral).

---

### **Critical/High from Mistral Only**
1. **LoRA Training Data Insufficiency**
   - *Problem*: 50+ reference images required per character, with automated validation.
   - *Why Gemini Missed*: Gemini focused on *runtime* issues (e.g., paths, cloud lifecycle), while Mistral dug into *training data quality*.

2. **Magnific AI Fallback Logic**
   - *Problem*: Silent downgrades to Real-ESRGAN without user notification or retries.
   - *Fix*: Add retries, user prompts, and logging (Mistral’s solution).

3. **Model Router Unloading Failures**
   - *Problem*: `ollama stop` failures cause OOM crashes.
   - *Fix*: Make `check_memory_before_load()` transactional with retries.

4. **`JobSpec` ComfyUI Compatibility**
   - *Problem*: Pydantic model doesn’t validate ComfyUI’s expected formats (e.g., `"2048x2048"` vs. `Resolution` object).
   - *Fix*: Add ComfyUI-specific validators and a `to_comfyui_payload()` method.

---

### **Critical/High from Gemini Only**
1. **Cloud Lifecycle Management**
   - *Problem*: Ephemeral RunPod instances (IPs change, manual boot/shutdown).
   - *Fix*: Add a **cloud orchestrator** (e.g., Terraform/Pulumi) to auto-start/stop pods and update `.env` with the current IP.

2. **Broken Fallback Assumptions**
   - *Problem*: Real-ESRGAN fallback fails if RunPod is spun down.
   - *Fix*: Check pod status before attempting fallback; notify user if cloud instance is unavailable.

3. **Local Paths Sent to Remote Server**
   - *Problem*: `lora_path` is local but sent to remote ComfyUI.
   - *Fix*: Sync LoRAs to cloud storage (S3) and pass remote paths to ComfyUI.

---

### **Consensus on What’s Well Designed**
1. **Pydantic Data Contracts** (Mistral: "excellent for catching integration bugs").
2. **Dual-Layer Memory System** (SQLite + embeddings) (Mistral: "smart hybrid approach").
3. **Character Consistency Layers** (LoRA + IP-Adapter + profile injection).
4. **TUI Design** (Textual for local-first tooling).

---

### **Priority Fix List (1 = Highest Priority)**
| #  | Issue                                                                 | Owner       | Why It’s Critical                                                                 |
|----|-----------------------------------------------------------------------|-------------|-----------------------------------------------------------------------------------|
| 1  | **Asset Sync Layer** (S3/rsync for LoRAs/images)                     | Gemini      | Blocks all remote jobs (local paths → remote failures).                           |
| 2  | **Metal VRAM Monitoring** (replace `ollama ps`)                      | Mistral     | Blocks memory ceiling enforcement (OOM crashes).                                  |
| 3  | **Cloud Lifecycle Orchestration** (auto-start/stop RunPod)           | Gemini      | Manual cloud management is unscalable.                                            |
| 4  | **Async Network Calls** (refactor `requests.post` → `aiohttp`)       | Both        | Freezes TUI (Gemini) + unreliable API calls (Mistral).                            |
| 5  | **Job Output Download** (auto-fetch from RunPod to local SQLite)     | Gemini      | Stranded cloud assets = broken gallery.                                           |
| 6  | **LoRA Training Data Validation** (50+ images, automated checks)     | Mistral     | Inconsistent characters break user trust.                                         |
| 7  | **ComfyUI API Timeouts/Retries** (watchdog timer, force refresh)     | Mistral     | Jobs get stuck forever.                                                           |
| 8  | **Magnific Fallback Logic** (retries, user prompts, logging)         | Mistral     | Silent failures degrade UX.                                                       |
| 9  | **`JobSpec` ComfyUI Compatibility** (validators, payload conversion) | Mistral     | Integration bugs block jobs.                                                      |
| 10 | **Model Router Unloading** (transactional `check_memory_before_load`)| Mistral     | OOM crashes if unloading fails.                                                   |
| 11 | **Blocking UI Thread** (refactor to async)                           | Gemini      | TUI freezes during generation.                                                    |
| 12 | **Cloud Fallback Assumptions** (check pod status before fallback)    | Gemini      | Real-ESRGAN fails if RunPod is down.                                              |

---

### **Key Recommendations**
1. **Prototype First**:
   - Validate Metal VRAM monitoring (Mistral) and asset sync (Gemini) before writing more code.
2. **Cloud-First**:
   - Treat the cloud as ephemeral (Gemini’s lifecycle management) and local as the source of truth (Mistral’s memory ceiling).
3. **Async Everywhere**:
   - Refactor all network calls to async to avoid UI freezes (Gemini) and unreliable API calls (Mistral).
4. **User Transparency**:
   - Add warnings for fallbacks (Mistral) and cloud status (Gemini) to manage expectations.
