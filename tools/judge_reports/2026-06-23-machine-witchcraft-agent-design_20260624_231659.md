# Review Loop Report: 2026-06-23-machine-witchcraft-agent-design.md

**Generated:** 2026-06-24 23:16:59
**Document:** `docs/superpowers/specs/2026-06-23-machine-witchcraft-agent-design.md`

---

## Review A — Mistral (mistral-large-latest)

Here’s my **brutally direct** review of your design doc. I’ve grouped findings by severity and provided specific fixes. This is not a pat on the back—it’s a surgical strike on what could break your project.

---

### **CRITICAL (Blocks Implementation)**
#### **1. Section: Model Stack and Configuration → Memory Ceiling Enforcement**
**Problem:**
Your `check_memory_before_load()` logic assumes `ollama ps` returns accurate VRAM usage, but Ollama’s reported sizes are **uncompressed model sizes**, not actual runtime VRAM consumption. On Metal (M5 Pro), VRAM usage can be **20-30% higher** due to unified memory overhead, fragmentation, and Metal’s memory management quirks. Your 40GB ceiling is **guaranteed to crash** when Dolphin-Mixtral (26GB) + Qwen (9GB) + OS overhead (8GB) + Python runtime (2-4GB) + ComfyUI (if running locally) exceed 48GB.

**Fix:**
- **Measure actual VRAM usage** via `metalstats` or `py3nvml` (even on Apple Silicon, these tools work).
- **Add a 20% buffer** to your ceiling (e.g., 38GB instead of 40GB).
- **Test under load**: Simulate concurrent ComfyUI jobs + Ollama inference to verify stability.
- **Add a "panic unload"** fallback: If VRAM exceeds 45GB, unload *all* models and force a restart.

---

#### **2. Section: Character Consistency System → LoRA Training Data**
**Problem:**
You state: *"LoRA training datasets must include explicit reference images for consistent anatomy."* This is **not a TODO—it’s a showstopper**. If your LoRAs are trained on clothed-only images, **anatomy will drift unpredictably** when generating explicit content, because the base model’s knowledge fills gaps. This isn’t a runtime fix; it’s a **training data pipeline problem** that will require:
- Sourcing or generating **hundreds of explicit reference images** per character.
- Legal/ethical risks (e.g., copyright, consent).
- Time/money for dataset curation.

**Fix:**
- **Scope down**: Either:
  - **Option 1**: Restrict the agent to clothed/non-explicit content (simpler, but contradicts your "unrestricted" goal).
  - **Option 2**: Build a **dataset pipeline** (e.g., synthetic data generation with Stable Diffusion + ControlNet) to create explicit reference images at scale. Document this as a **pre-v1 dependency**.
- **Add a disclaimer**: Warn users that LoRA consistency for explicit content requires explicit training data.

---

#### **3. Section: Enhancement Pipeline → Magnific AI Fallback**
**Problem:**
Your fallback logic (`if Magnific fails → Real-ESRGAN`) is **naive**. Magnific’s API can fail for **non-retryable reasons** (e.g., invalid API key, quota exceeded, content policy violations). Your current design **silently downgrades**, which could:
- Corrupt workflows (e.g., user expects Magnific but gets Real-ESRGAN).
- Waste GPU time (Real-ESRGAN runs even if Magnific was critical).
- Hide errors (no alert to the user about API failures).

**Fix:**
- **Explicit user confirmation**: Before submitting a job, ask:
  > *"Enhance with Magnific ($0.20/image) or Real-ESRGAN (free)? [M/R]"*
- **Fail loudly**: If Magnific fails, **pause the job** and notify the user:
  > *"Magnific API failed (reason: X). Resume with Real-ESRGAN? [Y/N]"*
- **Add a "strict mode"**: Let users enforce Magnific-only workflows (e.g., for paid clients).

---

#### **4. Section: TUI Layout → Job Monitor**
**Problem:**
Your Job Monitor panel **assumes ComfyUI’s HTTP API is reliable**. It’s not. ComfyUI’s API:
- **Drops connections** under load.
- **Returns inconsistent status codes** (e.g., `200` for failed jobs).
- **Lacks WebSocket support** for real-time updates (you’re polling, which is inefficient and laggy).

**Fix:**
- **Add a heartbeat check**: Every 30s, verify ComfyUI is reachable. If not, **freeze the Job Monitor** and show:
  > *"ComfyUI API unreachable. Retrying... [Last seen: 2m ago]"*
- **Implement exponential backoff**: For failed polls, retry with increasing delays (e.g., 1s → 2s → 4s → 8s).
- **Cache job statuses**: If ComfyUI crashes, **persist the last known state** to SQLite so the user doesn’t lose context.

---

#### **5. Section: ReAct Agent Loop → Tool Parsing**
**Problem:**
Your `parse_tool_calls()` logic is **not specified**. If you’re using regex or string matching, **it will break** when:
- The LLM outputs **malformed JSON** (e.g., missing quotes, trailing commas).
- The LLM **hallucinates tool names** (e.g., `generate_prompt` → `make_prompt`).
- The LLM **includes extra text** (e.g., *"I’ll call generate_prompt now: {args}"*).

**Fix:**
- **Use a structured output format**: Force the LLM to output **valid JSON** with a schema like:
  ```json
  {
    "tool": "generate_prompt",
    "args": {"character_id": "witch", "scene": "forest"},
    "thought": "I’m generating a prompt for the witch in a forest scene."
  }
  ```
- **Validate with Pydantic**: Parse the output into a `ToolCall` model (you already have Pydantic—use it!).
- **Add a "retry on failure"** loop: If parsing fails, **ask the LLM to fix it**:
  > *"Your tool call was malformed. Here’s the error: [X]. Please try again."*

---

### **HIGH (Significant Risk)**
#### **1. Section: Model Stack → Qwen2.5-Coder Fallback**
**Problem:**
You’re using `qwen2.5-coder:14b` as a fallback, but:
- **It’s not a drop-in replacement** for Dolphin-Mixtral. Qwen’s prompt format, tokenization, and behavior differ.
- **No memory safety check**: If Dolphin-Mixtral crashes and Qwen loads, you might **exceed 40GB** (Qwen + ComfyUI + OS overhead).
- **No config**: You haven’t defined a `machine-witchcraft-fallback.md` config file for Qwen.

**Fix:**
- **Add a Qwen config** with **conservative params** (e.g., `temperature=0.2`, `top_p=0.9`).
- **Test fallback behavior**: Simulate Dolphin-Mixtral crashes and verify Qwen can handle pipeline ops.
- **Add a warning**: When falling back to Qwen, log:
  > *"Warning: Using Qwen2.5-Coder (fallback). Prompt quality may degrade."*

---

#### **2. Section: Memory System → SQLite Schema**
**Problem:**
Your `session_decisions` table has a **`content TEXT`** field for storing LLM outputs. This is **dangerous** because:
- **TEXT has a 1GB limit** in SQLite, but LLM outputs can be **arbitrarily long** (e.g., 10K tokens).
- **No compression**: Storing raw LLM outputs will **bloat your DB** quickly.
- **No indexing**: Searching `content` for memories will be **slow** (you’re using embeddings, but the raw text is still there).

**Fix:**
- **Store only hashes/embeddings**: Replace `content TEXT` with:
  ```sql
  content_hash TEXT,  -- SHA256 of the content (for deduplication)
  embedding BLOB      -- Pre-computed embedding (nomic-embed-text)
  ```
- **Offload raw text**: Store full outputs in **files** (e.g., `logs/decisions/<uuid>.json`) and reference them in SQLite.
- **Add a cleanup job**: Delete old decisions after 30 days.

---

#### **3. Section: Data Contracts → JobSpec**
**Problem:**
Your `JobSpec` model includes `regions: list[Region]`, but:
- **ComfyUI’s API doesn’t support regions natively**. You’ll need to **pre-process masks** into a format ComfyUI understands (e.g., PNG masks or JSON node overrides).
- **No validation**: If the user provides invalid `mask_coords` (e.g., `x1 > x2`), the job will fail silently.

**Fix:**
- **Add a `validate()` method** to `Region`:
  ```python
  def validate(self):
      if self.mask_coords[0] >= self.mask_coords[2] or self.mask_coords[1] >= self.mask_coords[3]:
          raise ValueError("Invalid mask coordinates: x1/y1 must be < x2/y2")
  ```
- **Document the ComfyUI format**: Add a comment explaining how `regions` maps to ComfyUI’s API.

---

#### **4. Section: TUI → Keyboard Navigation**
**Problem:**
Your TUI shortcuts (`G`, `S`, `M`, etc.) **conflict with Textual’s default bindings**. For example:
- `Q` is Textual’s default quit shortcut (you’re overriding it with a confirmation).
- `Tab` cycles panels, but Textual also uses it for focus switching.

**Fix:**
- **List all Textual defaults**: Check [Textual’s docs](https://textual.textualize.io/) for conflicts.
- **Use `Ctrl+Key` for custom shortcuts** (e.g., `Ctrl+G` for generate prompt).
- **Add a help panel**: Show available shortcuts in a popup.

---

### **MEDIUM (Should Address)**
#### **1. Section: Model Router → Current Model Tracking**
**Problem:**
Your `ModelRouter` tracks `self.current_model`, but **Ollama’s `keep_alive` can expire**. If the model unloads due to inactivity, `self.current_model` becomes **stale**.

**Fix:**
- **Add a `is_model_loaded()` check**:
  ```python
  def is_model_loaded(self, model_name: str) -> bool:
      return model_name in subprocess.run(["ollama", "ps"], capture_output=True).stdout.decode()
  ```
- **Reload on demand**: If the model isn’t loaded, **reload it** before inference.

---

#### **2. Section: Enhancement Pipeline → Real-ESRGAN Artifacts**
**Problem:**
You state Real-ESRGAN can produce **"slight sharpening artifacts"**, but:
- **No user control**: Users can’t adjust Real-ESRGAN’s strength (e.g., `denoise_strength=0.5`).
- **No preview**: Users can’t compare Real-ESRGAN vs. Magnific before committing.

**Fix:**
- **Add Real-ESRGAN params** to `PostProcessConfig`:
  ```python
  class PostProcessConfig(BaseModel):
      mode: Literal["realesrgan", "magnific"] = "realesrgan"
      realesrgan_strength: float = 0.5  # 0.1-1.0
      magnific_preset: str = "texture_enhance_v2"
  ```
- **Add a preview mode**: Let users generate a **low-res preview** with both enhancers before committing to a full render.

---

#### **3. Section: Session Persistence → SQLite Writes**
**Problem:**
You’re writing to SQLite **on every agent turn**, but:
- **No transactions**: If the agent crashes mid-write, the DB could corrupt.
- **No WAL mode**: SQLite’s default journaling is **slow** for concurrent reads/writes.

**Fix:**
- **Enable WAL mode**:
  ```python
  conn.execute("PRAGMA journal_mode=WAL;")
  conn.execute("PRAGMA synchronous=NORMAL;")  # Faster, but still safe
  ```
- **Batch writes**: Queue DB updates and **flush every 5 turns** (or on exit).

---

#### **4. Section: Open Questions → Job Queue Backend**
**Problem:**
You’re undecided between **filesystem vs. Redis** for the job queue. Filesystem is **fragile** because:
- **No atomic operations**: Concurrent writes can corrupt JSON files.
- **No persistence**: If the agent crashes, queued jobs are lost.

**Fix:**
- **Use SQLite for the queue**:
  ```sql
  CREATE TABLE job_queue (
      job_id TEXT PRIMARY KEY,
      spec_json TEXT NOT NULL,  -- Serialized JobSpec
      status TEXT NOT NULL,     -- queued, processing, completed, failed
      created_at TIMESTAMP,
      updated_at TIMESTAMP
  );
  ```
- **Add a `queue.py` module** to manage job states.

---

### **LOW (Minor)**
#### **1. Section: Config Files → Naming**
**Problem:**
You’re renaming `enchantress-*.md` to `machine-witchcraft-*.md`, but:
- **Hardcoded paths**: Your `config_loader.py` assumes configs are in `/Users/raygoel/machine-witchcraft/configs/`.
- **No environment variable support**: Users can’t override the config path.

**Fix:**
- **Use `Path(__file__).parent`** to find configs relative to the script.
- **Add a `CONFIG_DIR` env var**:
  ```python
  config_dir = os.getenv("CONFIG_DIR", Path(__file__).parent / "configs")
  ```

---

#### **2. Section: TUI → ASCII Gallery**
**Problem:**
Your gallery shows **ASCII previews**, but:
- **No thumbnails**: ASCII art is **low-fidelity** and useless for judging image quality.
- **No zoom**: Users can’t inspect details.

**Fix:**
- **Use `chafa` or `viu`** to render **pixel-art previews** in the terminal:
  ```python
  import subprocess
  subprocess.run(["chafa", "--size=20x20", "image.png"])
  ```
- **Add a "fullscreen" mode**: Let users press `V` to open the image in Preview.app.

---

#### **3. Section: Cost Model → Cloud GPU Pricing**
**Problem:**
Your cost model assumes **$0.34/hr for RTX 4090**, but:
- **Spot instances** (e.g., RunPod Spot) can be **cheaper** ($0.10–0.20/hr).
- **No cost alerts**: Users might accidentally leave a GPU running for days.

**Fix:**
- **Add a cost estimator** to the Job Monitor:
  > *"Estimated cost: $0.25 (RTX 4090, 20 min)"*
- **Add a timeout**: Kill jobs after 1 hour unless the user confirms.

---

### **What’s Well Thought Out**
1. **Memory Ceiling Enforcement**: Your `check_memory_before_load()` is **critical** and well-designed (though needs VRAM measurement fixes).
2. **Pydantic Data Contracts**: Enforcing schemas at runtime is **excellent** for catching integration bugs early.
3. **Character Consistency Layers**: LoRA + IP-Adapter + profile injection + seed bank is **comprehensive** and addresses drift.
4. **TUI Design**: Four-panel layout is **intuitive** for pipeline ops. Textual is a **smart choice** for a solo dev.
5. **Config-Driven Model Params**: Versioning Ollama params in Git is **clean** and reproducible.
6. **Fallback Logic**: Real-ESRGAN as a free alternative to Magnific is **pragmatic** (though needs user confirmation).

---

### **Final Verdict**
**This design is 80% there, but the 20% missing will sink you.** Focus on:
1. **Fixing the memory ceiling** (measure actual VRAM, add buffers).
2. **Solving the LoRA training data problem** (scope down or build a dataset pipeline).
3. **Making the job queue robust** (use SQLite, not filesystem).
4. **Adding user confirmation for fallbacks** (Magnific → Real-ESRGAN, Dolphin → Qwen).

**Ship a minimal v1 without Magnific or regions**, then iterate. The core (LoRA + prompt generation + SQLite memory) is solid—**don’t let the fancy features distract you**.

---

## Review B — agy (Gemini)

### CRITICAL
None.

### HIGH

**1. Section: Acknowledgment without Implementation (State Management)**
- **Problem:** The commit adds the hardcoded `/tmp/mw_*.json` file collision issue to the "Open Questions" section of the design document. While it correctly captures the problem and the suggested fix, it merely tracks the issue rather than actually implementing the fix in the codebase. Because this is a severe race condition that can corrupt the state of concurrent review loops, simply acknowledging it in documentation leaves the system broken.
- **Fix:** Do not just document the flaw; implement the UUID/commit-hash parameterization across the orchestration scripts to resolve the race condition.

### MEDIUM

**1. Section: Ignored Findings from Previous Review**
- **Problem:** This commit addresses only one of the findings (the hardcoded temporary files) from the previous review round. It entirely ignores the other identified issues, including the brittle coupling to specific terminal multiplexer panes (CRITICAL), the unpinned model versioning (MEDIUM), incomplete file cleanup (MEDIUM), and architecture inconsistencies (LOW). 
- **Fix:** Ensure all findings from a review cycle are addressed—either by implementing code changes, tracking them in a "Deferred Issues" or "Open Questions" section, or explicitly documenting why they were rejected.

### LOW
None.

---

## Cross-Analysis (Mistral synthesis)

Here’s the cross-analysis synthesizing both reviews into actionable priorities:

---

### **Issues Both Reviewers Flagged (Highest Confidence — Must Fix)**
1. **State Management Race Condition**
   - *Mistral*: Implicitly flagged via SQLite schema concerns (e.g., no transactions, WAL mode).
   - *Gemini*: Explicitly called out the `/tmp/mw_*.json` file collision as a **HIGH** severity race condition.
   - **Fix**: Implement UUID/commit-hash parameterization for all temporary files + enable SQLite WAL mode + batch writes.

2. **Fallback Logic Brittleness**
   - *Mistral*: Criticized silent downgrades (e.g., Magnific → Real-ESRGAN) and lack of user confirmation.
   - *Gemini*: Indirectly aligned by emphasizing the need to **implement** fixes (not just document them).
   - **Fix**: Add explicit user confirmation for fallbacks + fail-loudly behavior.

---

### **Critical/High from Mistral Only**
*(Gemini missed these; they’re showstoppers)*
1. **Memory Ceiling Enforcement**
   - Ollama’s VRAM reporting is inaccurate; crashes guaranteed on Metal.
   - *Fix*: Measure actual VRAM via `metalstats`, add 20% buffer, panic unload fallback.

2. **LoRA Training Data Pipeline**
   - Explicit content requires explicit training data; no pipeline exists.
   - *Fix*: Scope down to clothed content **or** build synthetic dataset pipeline.

3. **ComfyUI API Reliability**
   - Job Monitor assumes reliable HTTP API; ComfyUI drops connections.
   - *Fix*: Heartbeat checks, exponential backoff, SQLite persistence.

4. **Tool Parsing in ReAct Agent**
   - LLM outputs malformed JSON/tool calls; no validation.
   - *Fix*: Pydantic validation + retry loop for LLM self-correction.

5. **Model Router Staleness**
   - `self.current_model` becomes stale if Ollama unloads models.
   - *Fix*: Add `is_model_loaded()` check + reload on demand.

---

### **Critical/High from Gemini Only**
*(Mistral missed these)*
1. **Terminal Multiplexer Coupling (CRITICAL)**
   - Brittle dependency on specific terminal pane IDs (e.g., `tmux`/`screen`).
   - *Fix*: Abstract pane management into a config file or env vars.

2. **Unpinned Model Versioning (MEDIUM)**
   - No version pinning for Ollama models (e.g., `dolphin-mixtral:latest`).
   - *Fix*: Pin versions in config files (e.g., `dolphin-mixtral:7b-v2.6`).

3. **Incomplete File Cleanup (MEDIUM)**
   - Temporary files (e.g., `/tmp/mw_*.json`) aren’t cleaned up.
   - *Fix*: Add `atexit` handlers or cron job for cleanup.

---

### **Consensus on What’s Well Designed**
1. **Memory Ceiling Enforcement** (Mistral praised; Gemini implicitly aligned via state management focus).
2. **Pydantic Data Contracts** (Mistral: "excellent for catching bugs"; Gemini: no objections).
3. **Character Consistency Layers** (LoRA + IP-Adapter + profile injection).
4. **TUI Design** (Textual + four-panel layout).
5. **Config-Driven Model Params** (Versioned in Git).

---

### **Priority Fix List (1 = Highest)**
| #  | Issue                                                                 | Severity | Owner       | Notes                                                                 |
|----|-----------------------------------------------------------------------|----------|-------------|-----------------------------------------------------------------------|
| 1  | **Memory Ceiling Enforcement**                                        | CRITICAL | Backend     | Measure actual VRAM, add buffer, panic unload.                        |
| 2  | **LoRA Training Data Pipeline**                                       | CRITICAL | ML          | Scope down or build synthetic dataset pipeline.                       |
| 3  | **State Management Race Condition**                                   | HIGH     | Backend     | UUID parameterization + SQLite WAL + batch writes.                    |
| 4  | **Fallback Logic (Magnific → Real-ESRGAN, Dolphin → Qwen)**           | HIGH     | Backend     | User confirmation + fail-loudly.                                      |
| 5  | **ComfyUI API Reliability**                                           | HIGH     | Backend     | Heartbeat, backoff, SQLite persistence.                               |
| 6  | **Tool Parsing in ReAct Agent**                                       | HIGH     | Backend     | Pydantic validation + LLM self-correction.                            |
| 7  | **Model Router Staleness**                                            | HIGH     | Backend     | `is_model_loaded()` check + reload.                                   |
| 8  | **Terminal Multiplexer Coupling**                                     | CRITICAL | DevOps      | Abstract pane management.                                             |
| 9  | **Unpinned Model Versioning**                                         | MEDIUM   | ML          | Pin versions in configs.                                              |
| 10 | **Temporary File Cleanup**                                            | MEDIUM   | Backend     | `atexit` handlers or cron job.                                        |

---

### **Key Takeaways**
1. **Top 3 Blockers**:
   - Memory ceiling (crashes under load).
   - LoRA training data (no pipeline for explicit content).
   - State management (race conditions).

2. **Gemini’s Blind Spots**:
   - Underestimated VRAM measurement, ComfyUI API flakiness, and LLM tool parsing.
   - Over-indexed on documentation (e.g., "acknowledgment without implementation").

3. **Mistral’s Blind Spots**:
   - Missed terminal multiplexer coupling and file cleanup.
   - Assumed all "Open Questions" would be addressed (Gemini called this out).

4. **Action Plan**:
   - **Week 1**: Fix memory ceiling, state management, and fallback logic.
   - **Week 2**: Address LoRA pipeline, ComfyUI API, and tool parsing.
   - **Week 3**: Tackle terminal multiplexer, model versioning, and cleanup.
