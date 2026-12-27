# Spec: Phase 1 Foundation — Pod image + PodManager, QA + Ledger, `agent/graph/`

- **Date:** 2026-12-14 (rev 2, same day: specialist sign-off resolutions applied, see section 13)
- **Author:** code-architect
- **Status:** REVISED after three SIGN-OFF WITH CHANGES verdicts (backend-dev, sql-schema-expert, qa-tester). Ready to implement once Ray answers the remaining questions in 11.2 (N1-N3). Increment 0 waits on N1 (commit policy).
- **Tier:** Feature (full loop)
- **Companion documents (specialist-owned, normative where this spec cites them):**
  - `2026-12-14-phase1-ledger-ddl-draft.sql`: sql-schema-expert's ledger DDL. 17 tables + views, STRICT, SQLite ≥ 3.38. **It replaces the contract table that was in this spec's rev 1.**
  - `2026-12-14-phase1-adversarial-test-matrix.md`: qa-tester's matrix, about 230 rows, ID prefixes `ID-`/`HF-`/`LK-`/`PS-`/`PA-`/`VC-`/`AG-`/`CI-`/`PM-`/`TN-`/`RL-`/`GR-`/`LG-`/`RP-`/`CAL-`. Every row tagged S1 is an acceptance test for its increment.
- **Supersedes:** `2026-06-23-machine-witchcraft-agent-design.md` sections 3, 4, 8, 9 and 10. Its Pydantic-at-boundaries rule is kept.
- **Builds on:** `2026-09-17-face-identity-verification.md`, `2026-09-16-clothing-segmentation-regions.md`, `2026-09-16-flux-pose-derived-detail-regions.md`, and the hazard registry in `agent/workflow_graph.py`'s module docstring.

### Ray's decisions already recorded (2026-12-14)

| Q | Decision |
|---|---|
| Q1 | Delete dead World-1 code. `prompt_builder.py`/`prompt_lexicons.py` are **not** World-1 and still need an answer: N3. |
| Q2 | $3 session cap; 15 min idle timeout; terminate after each `render`; `--keep-pod` opts out |
| Q3 | DONE: 11 ComfyUI pods and the Romania volume `2gu480bbnj` deleted. Training volume `hk9c7i87ke` and its 3 stopped pods are **kept and must never be touched** (reap allowlist). |
| Q4 | CA-MTL-1 only; no cross-DC failover |
| Q5 | Private GHCR |
| Q6 | GPU fallback, cheapest ≥ 48 GB first: A40 → RTX A6000 → L40S |
| Q7 | Yes: ~40-image labelling session (protocol in 5.10) |
| Q8 | Wardrobe modes `clothed \| nude \| nude_draped` |
| Q9 | Yes (LoRA catalog tracked) |
| Q10 | H6 single-FaceDetailer is the baseline; E2 still runs as a check |
| Q11 | Yes: set a RunPod account spend limit as the final backstop |

---

## 0. Ground truth checked against the code

**Measured baseline on the live tree (backend-dev, 2026-12-14, after the concurrent edits):**

| Check | Result |
|---|---|
| `ruff check .` | **116 errors**: 110 in `scratch/`, 5 `DTZ005` in `tools/`, 1 in `mcp_creative_server.py` |
| `ruff format --check .` | 8 files would be reformatted |
| `mypy agent` | **0 errors** (also 0 on the 28-file scope in section 6) |
| `pytest -m "not slow"` | **601 pass / 5 fail**, all in `tests/test_video.py` (the CogVideoX workflow file is missing) |
| agy's "227/227, ruff 0, mypy 0" | not reproducible |

Rev 1 of this spec reported 103 ruff errors and 1 mypy error. That was an earlier state of a tree that was changing during the review.

| Claim | What the repo shows | Consequence |
|---|---|---|
| "The repo .venv is Python 3.11" | `.venv` is **3.14.7**. `pyproject.toml` has no `[project]`/`requires-python`. **HEAD's** `uv.lock` says `requires-python = ">=3.14"`; the **uncommitted diff** changes it to `">=3.11"`. ruff targets py314 and mypy targets 3.14. There is no `.python-version` and no CI config. | The mismatch is metadata. Inc 0 does **not** commit the `uv.lock` diff: it adds `[project] requires-python = ">=3.14,<3.15"` and `.python-version`, then regenerates the lock under 3.14. `agent/models.py:181` needs PEP 649, so 3.14 is a hard floor. |
| Working tree | About 3.4k uncommitted lines plus untracked runners and tests. The tree changed during the review. | Inc 0 commits it under the commit policy (N1), in the order given in 7.0. |
| MAC-28 | It was a collision with node `"301"` in region k=2's band. The tree now clones node 30 at `"199"`, inside the body-LoRA band, which is the **third** squat of a band (body chain 100.., face chain 150.., clone 199). The clone happens only when node 43 or 44 exists. | The allocator (Inc 7b) ends this. With detailers pruned, the clone must be skipped. |
| `patch_scalars()` | **Already changed in the tree (agy, unflagged):** `workflow_graph.py` ~966-971 now writes width/height to nodes `30` and `199` on every call. This is E3's behaviour, live with no flag, and it breaks parity with the recorded hero5 `workflow.json` (node 30 = 1024×1024 there). | Inc 0, in its own commit, puts it behind `patch_model_sampling_dims` (default **False**) with a test for each state. Golden parity runs on the flag-off path. |
| Identity "antelopev2 ≥ 0.70" (audit) | The measured buffalo_l corpus gives a persona_1 median of 0.379, **p10 of 0.138**, and 11/51 below 0.25. The cross-identity max of 0.170 comes from **one** other identity (persona_2, n=103, correlated samples). | buffalo_l (D7). Thresholds are re-derived on gold_v2 from Ray's labels (5.10). The stage-0 short-circuit is heavily guarded (4.5). |
| HF "40-50" | agy's `hf_energy` is unmasked, RGB-mean, at native resolution. Synthetic measurements (qa-tester): grain σ=2 already reaches the band; JPEG q75 drops the value 16×; resizing changes it 2-7×. | The masked metric is redefined with format, resolution and grain controls (5.3). It cannot gate until calibrated. |
| Pre-render screen via `pose_regions.py` | MediaPipe returns no pose on skeleton PNGs. `JOINTS` has 6 landmarks. | Skeleton keypoint JSON is the source of truth (5.5). |
| Face morph | In hero5/H6, PuLID feeds only the main guider (node 22). **The FaceDetailers never had PuLID.** Every recorded workflow has **two** FaceDetailer-class nodes: 43 (face, `face_yolov8m`) and 44 (hands, `hand_yolov8s`). | Invariants count *face* detailers by detector, not by class_type (4.4). E2 is buildable (4.4 knob placement). |
| `ComfyUIClient` | `wait()` ignores `status`; any transport error aborts a job that is still running; agy's `_upload_cache` (`comfy.py` ~77) is keyed `(digest, subfolder)` with no endpoint identity; there are 3 `print()` calls. | Inc 0.5 (3.4). |
| Volume layout | The real tree is **`/workspace/runpod-slim/ComfyUI`**, not `/workspace/ComfyUI`. Several nodes hard-code `folder_paths.models_dir` (PuLID InsightFace loader, facexlib, controlnet_aux, possibly FASHN/CLIPSeg). | Image symlinks its `models/` to the volume (3.1). |
| `tools/start_comfy_relay.sh`, AGENTS.md "ComfyUI first" | They tunnel via `ssh.runpod.io` and run `lsof \| xargs kill -9`. | **They stay valid until Inc 2/3 supersede them.** They are then updated, not before. |
| CLAUDE.md `htmp_runner.py` / Docker files / "logs parsed downstream" | None of these exist. | Exit codes and versioned JSON sidecars are the only machine contracts. CLAUDE.md is fixed in Inc 9. |
| Explicit content in commit candidates | `prompt_studio.json` and `prompt_persona2_skirt.json` are untracked and **not** gitignored (`.gitignore` lists only `prompt.json` and `prompt_capybara.json`). `scratch/wave1/*.py` holds about 40 lines of explicit prompt text. The recorded hero5 `*.workflow.json` contain prompts. `characters/persona_1.json` and `prompt_persona2.json` are **already tracked** and their diffs add explicit descriptors. | Commit policy N1 (7.0). Fixtures use placeholder prompts. |

---

## 1. Goals and non-goals

### 1.1 Goals (definition of done)

1. **G1 Cost-bounded, reproducible GPU sessions.** One command brings up a healthy ComfyUI in ≤ 6 min on a cold host and ≤ 2 min when the image is cached. Billing is bounded **on the pod** by an **absolute deadline** that survives container restarts, plus the idle timeout. A sleeping or crashed Mac cannot leak money. A global kill switch needs only `RUNPOD_API_KEY`. The first image reproduces the validated volume stack.
2. **G2 Every render scored and traceable.** Each stage gets `qa.<evaluator>.<thr8>.json` (`qa.json` is a copy of the latest), `workflow.json`, `meta.json` (model hashes, image/ComfyUI version, experiment/arm) and `stage.json` (resume state). A derived SQLite ledger and static contact sheets sit on top.
3. **G3 Throwaway scripts no longer needed.** `pipeline.py render recipes/persona1_two_stage_v1.json` builds the H6 single-FaceDetailer recipe. Golden parity: canonical-equal to the recorded H6 graph and, with a declared waiver, to hero5. Then `scratch/wave1/` is deleted.
4. **G4 An honest green Iron Gate.** `tools/ci.sh` passes on 3.14, with no silent skips, strict markers, unawaited-coroutine warnings treated as errors, no `Any` leaking from untyped imports in `agent.qa`, and lint rules that enforce section 9. World-1 is gone.

### 1.2 Non-goals

Unchanged from rev 1:
- the Gemma planner/composer/orchestrator;
- automatic retry on QA verdicts;
- WebSockets;
- fused or zero-copy stages;
- cross-DC failover (Ray: Q4 = CA-MTL-1 only);
- serverless;
- converting the `refine-skin`/`upscale`/`swap-garment` runners into stage kinds;
- `enrich_prompt.py` transport;
- persona v2 LoRA, SMPL-X and video;
- renumbering the legacy node bands 100-519 (D9).

---

## 2. System overview

```mermaid
flowchart LR
  subgraph Mac["Local Mac (Python 3.14)"]
    CLI["pipeline.py<br/>render | pod | qa | label | sheet | ledger | legacy verbs (subprocess)"]
    RUN["agent/runner.py"]
    REC["agent/recipe.py"]
    FB["agent/image.py FluxBackend.run_stage()"]
    G["agent/graph/* (pure)"]
    CC["agent/comfy.py ComfyUIClient"]
    PM["agent/pod/manager.py"]
    SX["agent/pod/sshexec.py SSHExec + tunnel.py"]
    API["agent/pod/runpod_api.py"]
    QA["agent/qa/*"]
    LED["agent/ledger/* (derived)"]
    SHEET["agent/report/contact_sheet.py"]
    ST[("$MW_STATE_DIR: labels.jsonl, pod_sessions.jsonl, pod.lock (non-derivable, backed up)")]
    FS[("output/runs/run_id/: run.json, idx_name.{stage,meta,qa.*,workflow}.json, png")]
  end
  subgraph Pod["RunPod pod (CA-MTL-1, disposable)"]
    T["tini (PID 1) -> entrypoint"]
    SSHD["sshd (key from MW_SSH_PUBKEY or PUBLIC_KEY)"]
    COMFY["ComfyUI 127.0.0.1:8188 under supervisor"]
    WD["mw-watchdog: absolute deadline + idle"]
    VOL[("/workspace (network volume)<br/>runpod-slim/ComfyUI/models, mw/*")]
  end
  CLI --> RUN --> REC
  RUN --> FB --> G
  FB --> CC
  RUN --> QA
  RUN --> LED
  CLI --> PM --> API
  PM --> SX -->|"ssh -L 8189:127.0.0.1:8188, direct TCP 22"| SSHD
  CC --> SX
  T --> SSHD
  T --> COMFY --> VOL
  T --> WD -->|"REST: terminate self"| RP[("RunPod API")]
  API --> RP
  PM --> ST
  LED --> ST
  LED --> FS
  SHEET --> LED
```

Dependency direction is unchanged and enforced by `tests/test_architecture.py`, which uses ast-parsed imports:
- `agent.pod` imports nothing from `agent.graph`, `agent.qa` or `agent.ledger`;
- `agent.graph` imports no `httpx`, `PIL` or `agent.comfy`;
- the identity gate can load only buffalo_l (ID-10).

The in-process vs subprocess split is the same as rev 1: the new verbs run in-process, and the legacy verbs stay subprocess with unchanged behaviour.

---

## 3. Pillar 1: pod image + PodManager

### 3.1 Image design

**Preconditions for Inc 1 (none can be skipped):**
- **P-1.** A real pod (stock image, the current flow) has had deps **freshly installed** (Impact-Pack requirements **without the `sam2` line**) **and** a PuLID render validated on it. Only then is `pip freeze` taken.
- **P-2.** The following are harvested from that pod into `docker/`:
  - ComfyUI core: `git -C /workspace/runpod-slim/ComfyUI rev-parse HEAD` **and** `git diff` (any core modification goes to `docker/patches/comfyui-core.patch`).
  - Per node pack: `git remote -v` (records **fork identity**; `balazik/ComfyUI-PuLID-Flux` and `lldacing/ComfyUI-PuLID-Flux-Enhanced` have different `ApplyPulidFlux` inputs), `rev-parse HEAD`, `git diff` → `docker/patches/<pack>.patch`. The PuLID `forward_orig` patch must be among them; if it was applied by editing a file outside git, the file itself is captured.
  - `/object_info` JSON → `tests/fixtures/object_info_locked.json`.
- **P-3.** The registry credential (a GitHub PAT with `read:packages`) is registered in RunPod, and a private-GHCR pull is verified on a **CPU pod** (Check G, section 8).

| Item | Decision |
|---|---|
| Base | `nvidia/cuda:<12.x>-cudnn-runtime-ubuntu22.04`, pinned by digest |
| PID 1 | `tini`. The entrypoint creates `/run/mw`, then starts sshd, the ComfyUI supervisor and the watchdog. SIGTERM is propagated (Check J). |
| Pod Python | 3.12 (uv), independent of the Mac's 3.14 |
| Lock | `docker/comfy.lock`: `comfyui: {repo, commit, patch}`, and per pack `{repo (remote url), commit, patches}`. CI runs `git apply --check` for every patch against its pinned commit. **The ComfyUI core commit and the PuLID patch are locked together:** changing either requires re-running P1-T5/T6. |
| Node packs | Impact-Pack (frozen requirements minus sam2; `install.py` **not** run, which is safe only because all deps come from the frozen lock and `--quick-test-for-ci` proves it), Impact-Subpack, PuLID-Flux (+ patch, fork recorded), FASHN-VTON, KJNodes, CLIPSeg, Detail-Daemon, controlnet_aux. **No ComfyUI-Manager.** |
| Pip | `docker/requirements-pod.lock` (`uv pip compile --generate-hashes` from P-1's freeze), installed with `--require-hashes`. **Exactly one of onnxruntime / onnxruntime-gpu** (the `-gpu` one). A CI assertion fails if both resolve. |
| Baked into the image | facexlib weights (small) under the **image's** paths only. **Nothing may be baked under `/workspace`**: the volume mounts over it. |
| Model paths | (a) `extra_model_paths.yaml` with `base_path: /workspace/runpod-slim/ComfyUI/models`, for loaders that honour it. (b) **And** the entrypoint symlinks `<image>/ComfyUI/models → /workspace/runpod-slim/ComfyUI/models`, because PuLID's InsightFace loader (`models/insightface/models/antelopev2`), facexlib (`models/facedetection`), controlnet_aux and possibly FASHN/CLIPSeg hard-code `folder_paths.models_dir`. **`custom_nodes` is never symlinked** (it comes from the image). A unit test parses both templates plus every injector and asserts that each referenced folder (unet, clip, vae, loras, controlnet, ultralytics/bbox, insightface, pulid, …) resolves under the yaml or the symlinked dir. |
| Volume writes | Only `/workspace/mw/{input,output,hf_cache,torch_cache,annotators,ultralytics_cfg,hash_cache.json,logs}`. ComfyUI runs with `--input-directory`/`--output-directory` there. The `runpod-slim` tree is read-only by convention (rollback path). |
| Download redirects | `HF_HOME`, `TORCH_HOME`, controlnet_aux `annotator_ckpts_path`, `YOLO_CONFIG_DIR` all point to `/workspace/mw/…`. `HF_HUB_OFFLINE=1` by default; `MW_ALLOW_DOWNLOADS=1` for one priming run. |
| Network | Exposed ports: **`22/tcp` only**. No HTTP ports at all. ComfyUI binds `127.0.0.1:8188`. Check I: public `IP:8188` and `IP:8189` must be unreachable. |
| SSH key | The entrypoint accepts `MW_SSH_PUBKEY` (ours) **or** `PUBLIC_KEY` (RunPod's; custom images receive the var but do nothing with it unless handled). With neither present, sshd is **not** started, a loud error is logged, and the watchdog still runs, so the pod still dies by deadline. |
| Supervisor | Launches ComfyUI, writes `/run/mw/comfy.pid`, `wait`s, restarts with backoff. After 5 crashes in 5 min it writes `/run/mw/comfy.failed` and stops. |
| `mw-watchdog` | Section 3.2 "Budget". stdlib only. |
| `mw-hash` | As rev 1: lazy, cached by `(relpath, size, mtime_ns)`. |
| Tags | `ghcr.io/rachitgoel89/mw-comfy:<git-sha>`; `:latest` is never used (validator). |
| CI build | GitHub Actions only (no local Docker): ubuntu-latest, free-disk step, buildx with registry layer cache. **Push only on `main` or a tag** (PR builds build without pushing). Budget 20-30 min per build; iterate on patches locally with `git apply --check` before pushing. CI runs `--quick-test-for-ci` and fails on any `IMPORT FAILED`; `mw-watchdog --self-test`; `mw-hash --self-test`; a single-onnxruntime check; a `docker history` scan for secrets. **Inc 1 does not merge before P-1..P-3 are done.** |

> controlnet_aux dropped 2026-12-14: no validated graph uses ComfyUI preprocessors (agy + CC agreed).

### 3.2 PodManager interfaces (`agent/pod/`)

```python
# agent/pod/models.py
class GpuChoice(BaseModel):
    gpu_type_id: str                         # verified against the API at Inc 2 (Check C)
    min_vram_gb: int = Field(ge=48)
    max_price_per_hr: float = Field(gt=0)

class PodConfig(BaseModel):                  # configs/pod.json (tracked, no secrets)
    image_ref: str                           # ":<sha>" required, ":latest" rejected
    network_volume_id: str                   # "m4st8dtubr"
    datacenter_id: Literal["CA-MTL-1"] = "CA-MTL-1"     # Ray Q4
    gpu_preferences: list[GpuChoice]         # Ray Q6: A40 -> RTX A6000 -> L40S, cheapest first
    allowed_cuda_versions: list[str]
    container_disk_gb: int = 40
    name_prefix: str = "mw-comfy"            # managed-pod regex ^mw-comfy-[0-9a-f]{8}$
    protected_pod_ids: frozenset[str]        # training volume hk9c7i87ke's 3 pods: never touched by reap
    protected_volume_ids: frozenset[str] = frozenset({"hk9c7i87ke"})
    idle_timeout_s: int = Field(default=900, ge=300)    # Ray Q2
    session_cap_usd: float = 3.0                         # Ray Q2
    boot_timeout_s: int = 900
    local_port: int = 8189
    ssh_key_path: Path
    registry_auth_id: str                    # Ray Q5: private GHCR, required

class PodState(StrEnum): ...                 # as rev 1
class PodSession(BaseModel):                 # as rev 1, plus:
    deadline_epoch: int                      # absolute UTC epoch seconds; the authoritative billing bound
    created_at_api: datetime | None          # from the API createdAt, NOT the Mac clock
    ended_at_source: Literal["down", "reap", "api_reconcile", "watchdog_reported"] | None
    billed_usd: float | None                 # reconciled from the API when available; else None

# agent/pod/sshexec.py  (Inc 2)
class SSHExec:
    """One-shot remote commands over direct TCP SSH. Pods are disposable, so host keys change:
    StrictHostKeyChecking=accept-new with a PER-SESSION known_hosts file
    ($MW_STATE_DIR/known_hosts/<session_id>), deleted on down()."""
    def __init__(self, host: str, port: int, key: Path, known_hosts: Path) -> None: ...
    async def run(self, argv: Sequence[str], *, timeout_s: float = 30.0) -> ExecResult   # argv joined with shlex.join; never a shell string from data
    async def read_file(self, path: str) -> bytes
    async def ls_glob(self, pattern: str) -> list[str]

class SSHTunnel: ...                         # as rev 1, moved to Inc 2; uses the same known_hosts file

# agent/pod/runpod_api.py
class RunPodAPI(Protocol):                   # list/get/create/terminate as rev 1
    ...
# REST field names (gpuTypeIds, gpuTypePriority, dataCenterIds, containerRegistryAuthId, networkVolumeId,
# ports, env, cloudType, volumeMountPath; response costPerHr, desiredStatus, portMappings, publicIp,
# lastStartedAt, createdAt) are UNVERIFIED (the OpenAPI host was unreachable offline). They are confirmed
# by recorded responses from Checks A-E before HttpxRunPodAPI is merged. Do NOT use "startSsh" (a GraphQL
# relic, not a confirmed REST field).

class PodManager:
    async def up(self) -> PodSession
    async def down(self, session: PodSession, reason: str) -> None      # shielded from cancellation
    async def status(self) -> list[RemotePod]
    async def reap(self, *, dry_run: bool = True, include_unmanaged: Sequence[str] = ()) -> list[str]
    async def keepalive(self, session: PodSession, seconds: int) -> None   # SSHExec writes /run/mw/lease_until; bounded by deadline_epoch
    def budget_remaining_usd(self, session: PodSession) -> float           # WALL-CLOCK (datetime.now(UTC) - created_at_api), never time.monotonic()
    @asynccontextmanager
    async def session(self, *, keep: bool = False) -> AsyncIterator[ComfyEndpoint]

class ComfyEndpoint(Protocol):               # as rev 1, plus:
    endpoint_id: str                         # pod_id or "local"; keys ComfyUIClient's upload cache
    async def find_outputs(self, filename_prefix: str) -> list[OutputRef]   # SSHExec ls on /workspace/mw/output
```

**`up()` sequence (fixed order):**
1. Take the **local exclusive lock** `$MW_STATE_DIR/pod.lock` (`fcntl.flock`). Held across reconcile and create (closes the two-terminal race, PM-05, RP-05).
2. Reconcile: `list_pods`. Adopt only a pod that passes **all** of these:
   - name matches `^mw-comfy-[0-9a-f]{8}$`;
   - `network_volume_id` matches;
   - `image_ref` equals the configured one;
   - `desiredStatus == RUNNING`;
   - remaining time to its deadline ≥ the estimated stage cost (PM-04/06/07).
   Managed pods that fail adoption are terminated. Pods in `protected_pod_ids`, or on a protected volume, are never touched.
3. Append `{seq, session_id, pod_name, state: creating}` to `pod_sessions.jsonl` (fsync).
4. `create_pod` with the ordered GPU list, `dataCenterIds=["CA-MTL-1"]`, `networkVolumeId`, `containerRegistryAuthId`, `ports=["22/tcp"]`, and env `MW_SSH_PUBKEY`, `MW_DEADLINE_EPOCH`, `MW_IDLE_TIMEOUT_S`, `MW_CAP_USD`.
5. **Price check:** if the response's `costPerHr` > that GPU choice's `max_price_per_hr`, **terminate immediately** and fail (PM-12). A list create cannot enforce per-choice ceilings server-side.
6. Wait for `RUNNING` + a mapped port for 22 (+ `publicIp`), within `boot_timeout_s`.
7. SSHExec reachable → start the tunnel → L1 (TCP) → L2 (`ComfyUIClient.system_stats()`) → L3 (required node classes) → READY. Release the lock.
8. Any failure after step 4: `down()` with the matching `end_reason`, then retry once with the next GPU choice.

**Budget (C1, A9):**
- `MW_DEADLINE_EPOCH = create_request_time + floor(cap_usd / max(choice.max_price_per_hr for all choices) × 3600)`. This uses the **worst-case price**, so the bound is safe before the real price is known, it counts image pull and boot time, and it is **absolute**, so a container or supervisor restart cannot reset it (PM-11/13/14, RP-06).
- At boot, the watchdog reads its own `costPerHr` and `createdAt`/`lastStartedAt` via `GET /pods/$RUNPOD_POD_ID`. It may only **tighten** the deadline (`createdAt + cap/costPerHr`), never extend it.
- The Mac-side `budget_remaining_usd` uses wall clock from `created_at_api`. A stage is refused if the remaining budget is below its estimated cost.

**Watchdog contract (PM-16..19):**
- Poll every 30 s.
- Activity = `queue_running`/`queue_pending` non-empty, **or** a new `/history` entry since the last poll (catches jobs shorter than 30 s), **or** `lease_until` in the future.
- The idle timer starts at the first successful `/system_stats` (ComfyUI up), and at boot if ComfyUI never comes up.
- **The deadline wins over activity**: a render in progress at the deadline is killed (RP-04).
- On terminate failure:
  - 401/403 → log `KEY_FORBIDDEN` every 60 s and retry. The watchdog never exits.
  - other errors → exponential backoff, capped at 60 s.

**Self-termination key (F2):**
- Primary: the pod-scoped `RUNPOD_API_KEY` that RunPod documents. What that key can actually do is unproven, so it is **tested first on a CPU pod** (Check F, ~$0.06/hr).
- **Specified fallback:** a restricted RunPod API key with pod-terminate scope, stored as a RunPod **secret** and injected as `MW_POD_API_KEY={{ RUNPOD_SECRET_mw_pod_key }}`. The watchdog prefers `MW_POD_API_KEY` when set.
- Inc 2 does not ship until one of the two passes Check F.

**`down()`:**
- Runs under `asyncio.shield` (PM-10): `terminate_pod`, then poll `get_pod` until 404/absent (Check E), then record `ended_at` with `ended_at_source="down"` and reconcile `billed_usd` if the API exposes it.
- On failure: non-zero exit, and print the pod id plus a manual command (`pipeline.py pod reap --yes --pod <id>`). A `$MW_STATE_DIR/pending_down` marker is written; **every** verb warns while it exists (PM-09).

**Liveness of a session (for reap, PM-27/28):**
- A session is live iff its owning CLI holds `$MW_STATE_DIR/sessions/<session_id>.lock` (flock) **and** its heartbeat file is newer than 120 s.
- A jsonl line alone never makes a session live. The jsonl reader tolerates a truncated last line (skips it with a warning).

**Global kill switch:** `pipeline.py pod reap --yes` needs **only** `RUNPOD_API_KEY`. It has no ledger or local-state dependency: it lists pods by API and terminates every managed-regex pod not held live. `--all-managed` ignores liveness. It never touches protected pods or volumes, or unmanaged pods unless they are passed by id.

**Recovery and the run-level budget (PM-24):** the 3-recoveries breaker and "replace the pod at most once" are counted **per run** across replacement pods, not per session.

### 3.3 Recovery ladder

| Trigger | Allowed steps |
|---|---|
| Transport error during `wait()` (tunnel/HTTP) | **Only** `SSHTunnel.ensure()`. **Never** `/free` or a ComfyUI kill while `queue_running` is non-empty and the tunnel was the failure (TN-05). Escalate only if, *after* the tunnel is restored, L2/L3 still fail. |
| Proven `ComfyUIExecutionError`, or L2/L3 failing with a healthy tunnel | Step 1: `POST /free {unload_models, free_memory}` → L2+L3. Step 2: read `/run/mw/comfy.pid`, **verify `/proc/<pid>/cmdline` contains `main.py`** (RL-02), `kill -TERM <pid>`, supervisor restarts, wait for L3 ≤ 180 s. Step 3: replace the pod (run-level, at most once). |
| `ComfyUISubmitError` (HTTP 400 `node_errors`) | **No recovery.** One exception: a `LoadImage` validation error (the input is missing on the new pod/volume) clears the upload cache and re-uploads, **once**. |
| `/run/mw/comfy.failed` | Step 3 |

- **Expectation (C12):** PuLID replaces the shared model's `forward_orig`, and that patch survives `/free` while the model is cached. Step 1 probably does **not** fix PuLID corruption; Step 2 probably does. P1-T5 decides, and if Step 1 fails it is removed for graphs containing `ApplyPulidFlux`.
- **After recovery** (C7/A7): before re-running a stage, look for its output **by deterministic prefix** (`endpoint.find_outputs(prefix)`), because `/history` is in-memory and lost on restart or replacement. If the file exists, download it and mark the stage completed. Otherwise retry once with a new attempt number.

### 3.4 ComfyUIClient hardening (Inc 0.5)

1. **`wait()` status parsing.** `entry["status"] = {status_str, completed, messages: [[kind, payload], …]}`.
   - `status_str == "error"` → `ComfyUIExecutionError` built from the `execution_error` payload fields `node_id, node_type, exception_type, exception_message`.
   - An `execution_interrupted` message → `ComfyUIInterruptedError`.
   - **`current_inputs` and `traceback` are never logged or put in exception text** (they can contain explicit prompts); keep them only in memory on the exception object.
   - No `status` key (older servers) → success **only if outputs are non-empty**.
   - `completed == true` with empty outputs (fully cached rerun) → explicit `ComfyUICachedNoOutputError`. The runner then resubmits with a cache-busting noop or uses `find_outputs`; the choice is documented in the runner.
2. **Transport retries.** Inside `wait()` and `is_pending()`, retry `httpx.TransportError` (covers ConnectError, ReadError, ReadTimeout, ConnectTimeout, WriteError, PoolTimeout, RemoteProtocolError) and HTTP 502/503/504 on `/history` and `/queue`. Bounded by the deadline **and** a consecutive-failure budget (default 20). Every retry is logged at WARNING with attempt/elapsed. An optional `on_transport_error` callback is wired to `SSHTunnel.ensure()` only.
3. **`submit()`.** HTTP 400 → `ComfyUISubmitError(node_errors=parsed)`. It is never retried by the transport retry (RL-10).
   - Client `prompt_id`: Inc 1 greps the pinned `server.py` for client prompt_id support. **ComfyUI does not de-duplicate on prompt_id**, so even when supported, a retry first checks `/history/{id}` and `/queue`.
   - Without support: submit is **never** auto-retried; "submit outcome unknown" is surfaced to the operator (RL-05/11). The default is the conservative path.
4. **Upload cache.** `_upload_cache` is keyed `(endpoint_id, digest, subfolder)`. `recover()` and pod replacement clear it.
5. **`system_stats()`.** New method returning the `/system_stats` JSON (used by L2 and meta.json).
6. **Logging.** The three `print()` calls become `logger.error` (status + truncated, prompt-free body).

### 3.5 Pillar 1 failure modes

Rev 1's F1-F14 still apply, amended as follows.

| # | Change |
|---|---|
| F1 | Bound is `MW_DEADLINE_EPOCH` (absolute, worst-case price), not uptime |
| F2 | Check F on a CPU pod first; restricted-key secret fallback specified |
| F3 | Plus the per-choice price check right after create |
| F7 | We never kill a PID we did not spawn; the ComfyUI PID is verified via `/proc/<pid>/cmdline` |
| F13 | flock + adoption criteria |

New rows:

| # | Failure | Mitigation |
|---|---|---|
| F15 | Two terminals run `up` | local flock (RP-05) |
| F16 | Mac sleeps; monotonic clock undercounts | wall-clock budget from the API's `createdAt` |
| F17 | Container restart resets the cap | absolute deadline (RP-06) |
| F18 | Recovery kills a healthy render on a tunnel blip | the trigger rules in 3.3 (TN-05) |
| F19 | `/history` lost after restart, so a finished job looks vanished | deterministic `filename_prefix` + `find_outputs` |
| F20 | Stale upload cache after pod replacement | cache keyed by endpoint + one LoadImage retry |
| F21 | `down()` fails | marker file + a warning on every verb + the global kill switch |

---

## 4. Pillar 3: `agent/graph/`, recipes, runner

### 4.1 Package layout and compatibility shim (A1)

The layout is as rev 1 (verbatim moves into `agent/graph/{core,loras,controlnet,staged,detail_regions,skin_refine,hires,scalars,pulid,img2img,text_encode,detailers,canonical}.py`). **The shim is NOT `import *`** (it skips underscore names, and there is no `__all__`):
- `agent/workflow_graph.py` keeps the namespace docstring and does **explicit** re-exports `from agent.graph.<mod> import name as name` for every public **and** private name that live code or tests import today, including `_hires_target`, `_region_rect`, `_region_crop_geometry`, `_NODE_MAP`, `_patch`, `_require_node`, `reserve`, `MAX_DETAIL_REGIONS`, `MAX_REGION_UPSCALE`, `_TILE_MULTIPLE` and `_RegionCrop`.
- It defines an `__all__` with the same names.
- **The name list is generated by a script** (`tools/list_module_names.py` dumps `dir(agent.workflow_graph)` at the Inc 7a base commit into `tests/fixtures/workflow_graph_names.txt`). `tests/test_graph_shim.py` asserts that every listed name is importable from `agent.workflow_graph` and is the same object as in `agent.graph`.
- Before the move, grep `tests/` for `monkeypatch.setattr("agent.workflow_graph.` / `mock.patch("agent.workflow_graph.`. Any hit must be retargeted to the defining module in the same commit, or the patch silently stops applying.

### 4.2 NodeAllocator (C5, A13)

```python
class NodeAllocator:
    """Monotonic, deterministic ids for NEW injectors: start = max(1000, max_numeric_id(wf) + 1)."""
    def __init__(self, wf: dict[str, Any], *, floor: int = 1000) -> None: ...
    def add(self, wf: dict[str, Any], class_type: str, inputs: dict[str, Any]) -> str   # uses reserve(); returns id
```
- **Strict freeze rule (C5):** new injectors (PuLID, img2img, split encode, detailer changes, the face-path clone, the face-LoRA chain) may emit **only ids ≥ 1000**. Each legacy injector may emit **only within its own documented band** (100-149 body LoRA, 200-219, 220-229, 250-349, 400-419, 500-519). Enforced per injector, by running each injector alone and diffing node sets. (The rev-1 test "legacy band OR ≥ 1000" passed on exactly the MAC-28 bug class.)
- The face-LoRA chain (150+) and the clone (199) move to the allocator. **The clone is created only if node 43 or 44 still exists after `configure_detailers`**; with both detailers pruned, no clone is made.
- `reserve()` semantics stay unchanged. Tests:
  - `add()` never returns an id in 100-519;
  - the **worst-case combination** (5 detail regions + body and face LoRAs + PuLID main and face + both detailers + img2img + split encode) has no collisions and stays deterministic (GR-16).

### 4.3 New graph builders

Same as rev 1, with these changes:
- **`apply_pulid(wf, alloc, spec, ref_image_name) -> PulidNodes`**
  - Main path only: it wraps the model that feeds guider `22` and repoints 22.
  - **Symmetric assertion (GR-06):** `17.model` stays `["30",0]` (BasicScheduler), as in hero5.
  - Injector input keys must equal the `required` inputs of `ApplyPulidFlux` in `tests/fixtures/object_info_locked.json`. This guards the balazik-vs-Enhanced fork difference.
- **Face-detailer PuLID (E2 arm 3)** is a separate builder: `apply_pulid_to_face_path(wf, alloc, pulid_nodes, face_model_handle)`. It adds a second `ApplyPulidFlux`, sharing the loaders, on the face-path model feeding 43. It is driven by `FaceDetailerSpec.pulid` (4.4), default **off**. The risk that it shares the patched model is called out and tested in P1-T7.
- **`configure_detailers(wf, face, hands)`**: unchanged, plus it identifies nodes **by detector model** (`face_yolov8m` vs `hand_yolov8s`, via the `bbox_detector` provider's `model_name`), not by the literal ids 43/44 or by class_type.
- **`patch_scalars(..., *, patch_model_sampling_dims: bool = False)`**: Inc 0 lands the guard, because the unflagged behaviour is already in the tree. When true it writes node 30 and any face-path clone.
- **`canonicalize(wf)` (C6):** a **Weisfeiler-Lehman-style** refinement.
  - Initial label = `(class_type, sorted literal inputs)`.
  - Iterate: label = hash(own label, sorted (input_name, source label, output_index) over in-edges, sorted (consumer label, input_name) over out-edges) until the partition is stable (≤ |V| rounds). Then order by label, breaking remaining ties by a canonical BFS from the output node(s).
  - Property tests (GR-22/23): (a) a random id relabelling gives an identical canonical form; (b) swapping any single edge between two identical-literal nodes (e.g. the two empty-negative `CLIPTextEncode`s, or equal-strength `LoraLoader`s) **changes** it.

### 4.4 Recipe and stage models (`agent/recipe.py`)

Rev 1's models are kept, with these changes:

```python
WardrobeMode = Literal["clothed", "nude", "nude_draped"]          # Ray Q8

class PulidSpec(BaseModel):            # main path only; apply_to_face_detailer REMOVED (C4)
    reference_image: Path; weight: float = 0.9; start_at: float = 0.0; end_at: float = 1.0
    model_file: str = "pulid_flux_v0.9.1.safetensors"

class FaceDetailerSpec(BaseModel):
    denoise: float = Field(gt=0, le=1); steps: int = 20; scheduler: str = "beta"
    loras: list[LoraSpec] = Field(default_factory=list)
    pulid: PulidSpec | None = None     # E2 arm 3 knob; requires waiver "pulid_on_face_detailer"

class RenderRecipe(BaseModel):
    schema_version: Literal[1] = 1
    recipe_name: str; character_id: str; wardrobe_mode: WardrobeMode
    pose_id: str | None = None         # SkeletonSpec id (B3)
    skeleton: Path | None = None
    experiment: ExperimentRef | None = None   # {id, arm, pair_key}; id/arm must exist in configs/experiments.json
    stages: list[StageSpec] = Field(min_length=1, max_length=4)
    overrides: frozenset[str] = frozenset()

STAGE_NAMES: Final = frozenset({"base", "krea_refine", "pose_lock", "refine"})   # frozen vocabulary (B6), legacy names included
```

**Invariants** (`check_invariants(recipe, catalog) -> list[Violation | Warning]`):

| Key | Rule | Level |
|---|---|---|
| `single_face_detailer` | at most 1 stage with `face_detailer` (FACE detailers only; hand detailers do not count) (GR-01/02) | violation |
| `single_pulid` | main-path `pulid` only in stage 0 | violation |
| `pulid_on_face_detailer` | `FaceDetailerSpec.pulid` set → needs this waiver (C4) | violation unless waived |
| `controlnet_txt2img_only`, `img2img_not_first` | as rev 1 | violation |
| `pulid_end_at` | `end_at < 1.0` | violation |
| `wardrobe_loras` | `clothed` forbids `nude`-tagged LoRAs on **every carrier**: body, face path, detail-region and skin-refine LoRA lists (GR-08..11) | violation |
| `nude_stack` | `nude` without the `nude`-tagged stack on stage 0's body path | **warning** (not a violation; see 13) |
| `nude_draped_stack` | `nude_draped`: same as `nude` (H6 used the nude stack) | warning |
| `lora_in_catalog` | every LoRA (normalised: basename, case-preserved, `loras/` prefix stripped) must be in `configs/lora_catalog.json` | violation |
| `controlnet_strength_floor` | pose strength < 0.5 | warning |
| `trigger_words` | see below | auto-fix + record |
| `stage_name_vocab` | `name ∈ STAGE_NAMES` | violation |

**Trigger-word rule (GR-12/13):**
- Body-path LoRA triggers are prepended to `t5xxl` (and `clip_l` if set), in catalog order. Comparison is idempotent: case-insensitive, whitespace-collapsed, trailing punctuation-insensitive, so a trigger already present is not duplicated.
- A **face-path-only** LoRA's trigger goes into nothing: the FaceDetailer reads the main conditioning, and adding a face-only trigger to the global prompt would leak it. This is recorded as `trigger_not_applied` in meta.
- The `clip_l ≤ 50 words` check runs **after** the prepend.

**Golden recipes:**
- `recipes/persona1_two_stage_v1.json` = H6 (single FaceDetailer in Stage 2) is the shipped default.
- `recipes/_parity_hero5.json` reproduces hero5 (FaceDetailer in both stages) and therefore declares `overrides: {"single_face_detailer"}`. It exists only for the parity test.

### 4.5 Backend and runner

The `run_stage` build order is unchanged from rev 1, with `configure_detailers` before the face-path clone decision, plus:
- **Deterministic output prefix (A7):** `SaveImage.filename_prefix = "mw/<run_id8>_<idx>_<attempt>"`, so the output on the volume is `/workspace/mw/output/mw/<run_id8>_<idx>_<attempt>_00001_.png`.
- **Stage state is file-first (B1, blocker):** `output/runs/<run_id>/<idx>_<name>.stage.json` (written atomically via tmp + `os.replace`).
  - Written at `planned`; rewritten at `submitted` (with prompt_id, filename_prefix, endpoint_id, session_id) and at each of `completed`, `downloaded`, `qa_done`, `failed`.
  - `output/runs/<run_id>/run.json` is written at run start (recipe sha256, character_id, wardrobe_mode, pose_id, experiment, git commit/dirty, overrides), so a run with zero completed stages is not lost.
  - The ledger only indexes these files.
- **Resume:** for each `submitted` stage: try `/history/{prompt_id}` on the current endpoint; else `find_outputs(prefix)`; else report "outcome unknown". Never resubmit blindly.
- **Stage-0 identity short-circuit (C3, ID-06):** skip the remaining stages **only if** all of the following hold, and otherwise record and continue:
  - `identity` metric `calibrated == true`;
  - `face_count == 1`;
  - `face_px ≥ min_face_px`;
  - verdict `DIFFERENT`;
  - the thresholds' `reference_sha256` equals the current reference.
  `--continue-on-identity-fail` overrides.
- **Blocking pre-render rules:** only `aspect_match` and `frame_margin` block (override `pose_screen`). Everything else is a warning (C11).

### 4.6 Pillar 3 failure modes

As rev 1, plus:
- the shim misses a private name → the generated-name test;
- `canonicalize` blesses a wrong graph → WL refinement plus property tests;
- the face detailer is identified by node id → by detector model;
- the face-path PuLID shares the patched model → default off, P1-T7.

### 4.7 Dead-code retirement (Q1: approved)

Delete in Inc 0's deletion commit (commit 5 in 7.0):
- `witchcraft.py`
- `mcp_creative_server.py`
- `agent/video.py`, `agent/loop.py`, `agent/router.py`, `agent/ollama_client.py`
- `agent/tools/` (whole package)
- `agent/db.py`; move `witchcraft.db` to `archive/` (gitignored)
- the tests `test_video.py`, `test_loop.py`, `test_router.py`, `test_ollama_client.py`, `test_safety.py`, `test_db.py`
- the Rocinante section of AGENTS.md
- each World-1 model in `agent/models.py` **only after a per-name grep shows zero references** (grep output pasted in the PR)

Also update the `agent/comfy.py` module docstring, which mentions `agent/video.py`.

**Not in this commit:** `agent/prompt_builder.py` and `prompt_lexicons.py` (only a test imports them; awaiting N3). `scratch/wave1/` is deleted in Inc 9, after parity.

---

## 5. Pillar 2: QA, ledger, contact sheets

### 5.1 Module layout

As rev 1. QA runs on the Mac (D10). Heavy imports stay local to I/O functions. mypy uses per-module overrides (`[[tool.mypy.overrides]] module = ["mediapipe.*","insightface.*","cv2.*","onnxruntime.*"] ignore_missing_imports = true`) and **`disallow_any_unimported = true` for `agent.qa.*`** (CI-04). The pure layers are fully typed.

### 5.2 Identity (C3)

- buffalo_l per the 2026-09-17 spec. **Largest face** is selected, and `face_count > 1` caps the verdict at `warn` (ID-03).
- `face_px < 80` → verdict `warn` with reason `small_face`, **never `DIFFERENT`** (ID-05). Full-body 768×1152 faces can fall below the 110 px corpus minimum.
- Thresholds are keyed to `reference_sha256`. If the character's reference changes, identity reverts to `calibrated: false` (ID-14).
- Thresholds are derived per 5.10. antelopev2 is informational only (CAL-ID-3); the architecture test forbids it as a gate (ID-10).
- Blind spot (pasted-on face) and the advisory `face_skin_hf_ratio` are as rev 1. Identity runs on every stage, and the sheet shows Δidentity.

### 5.3 Masked skin HF (C9)

The definition is as rev 1 (luma, 4-neighbour Laplacian, 3×3-inside-mask rule, FASHN `{torso, arms, legs}`), with these amendments:
- **Source format:** record `source_format`. Lossy input (JPEG/WebP) → value computed, verdict `warn: lossy_source`, excluded from calibration (HF-04).
- **Resolution:**
  - Native short edge ≥ 768 → downscale to 768 with **area** resampling.
  - Native short edge < 768 → **no upscale**; compute at native size and set verdict `warn: below_canonical_resolution` (HF-05).
  - Record `native_short_edge` and `scale_factor`. Values are comparable only within the same `scale_factor` bucket, and the sheet groups by it. The rev-1 "resize invariance" test is **dropped** (only an idealised image is invariant) and replaced with a test that pins the recorded scale factor.
- **Grain control:** also compute `grain_hf` = Laplacian variance on a **flat-region** sample (pixels in the eroded mask whose 7×7 local luma std is in the lowest decile). High HF with high `grain_hf` reads as grain, not pores: verdict `warn: grain_dominated` when `grain_hf / skin_hf_masked > ρ` (ρ calibrated with the grain-added positive control, HF-03).
- **Erosion and mask size:** erosion = `max(1, round(0.02 × short_edge))` px. The **2% area threshold applies post-erosion**. Report `skin_px` per class before and after erosion (HF-06).
- **Small mask:** `clothed` → `skip`; `nude`/`nude_draped` → `warn: nude_but_no_skin_found` (HF-07).
- **Positive controls (tests):** a grain-added copy and a JPEG-q75 copy of a good image must **not** get `pass`.
- The band is two-sided with **inclusive** edges `[lo, hi]` (HF-18). It is promotable only per 5.10.

### 5.4 Clothing leak (C10)

- Garment classes for `nude`: `{top, dress, skirt, pants, scarf}`. **`belt` is excluded and reported separately** as `belt_px` (a pearl waist chain can parse as belt, LK-03). `jewelry` is never a garment.
- `garment_px + torso_px == 0` → verdict `error: no_torso` (never 0.0, LK-07).
- `torso_px / body_px < 0.05` while `dress_px` is large (parser lumped torso into dress) → `warn: torso_absorbed` (LK-08).
- Cross-check (LK-06): always compute `drape_coverage = garment_px / body_px`. Under `nude`, `drape_coverage > 0.3` → `warn: mode_mismatch_draped?`. Under `nude_draped`, the leak gate is `skip` and `drape_coverage` is informational. Under `clothed`, `skip`.

### 5.5 Pose (C11, PA-*)

- **`SkeletonSpec`:** `{id, format: "openpose18", canvas: [w,h], keypoints, scale_about_centre: float, width_scale: float = 1.0, body_profile: "standard"|"wide_curvy" = "standard"}`. `width_scale` makes H6's widened skeleton reproducible from JSON (agy's refinement).
- **One shared function** `effective_keypoints(spec) -> dict[int, (x,y)]` applies `scale_about_centre` and `width_scale`. Both `render_openpose()` and the screen use it (PS-02/03/04).
- **Pre-render rules:**

| Rule | Status | Definition |
|---|---|---|
| `aspect_match` | **blocking** | relative tolerance: `abs((w/h) / (cw/ch) − 1) ≤ 0.01` (PS-01) |
| `frame_margin` | **blocking** | every present effective keypoint in `[0.03, 0.97]` |
| `wrist_separation` | **warn until calibrated** on the full pack (PS-05/06) | if `shoulder_width < 0.05` (profile/3-4 view) → `skip: degenerate_shoulders` (PS-07) |
| `head_present` | warn | nose + ≥ 1 eye/ear |
| any rule with a needed keypoint `null` | `skip` | never `pass` |

- PNG-only skeletons → the whole screen is `skip`. The report and sheet show **"pre-screen not run"**.
- **Post-render adherence (PA-02/03/08):**
  - Mapping as rev 1. **Eyes/ears 14-17 are unmapped** (stated).
  - Refuse to compare (`skip: aspect_mismatch`) when the render's and skeleton's aspect ratios differ beyond 1%.
  - Require at least **6 joints** visible in both, else `warn: too_few_joints`.
  - Compute `pose_error` under the identity mapping **and** the L/R-swapped mapping. If swapped is lower by > 20%, report `warn: lr_swapped`.
  - BlazePose gives occluded joints high visibility, so visibility alone does not filter hallucinations. Each joint's error is also clipped at 1.0 torso-length, and the metric is the median.
  - All pose metrics are `calibrated: false` until 5.10.

### 5.6 Vision critic (VC-05, VC-08)

Same as rev 1 (schema without an identity score), plus:
- **Property test:** `overall(report_with_vlm) == overall(report_without_vlm)` for every fixture.
- Notes are **HTML-escaped** on the sheet (they are model output).
- Display-reliability bar: ≥ 30 labelled images with **≥ 10 positives per boolean field**, and a κ **lower 95% CI bound ≥ 0.3**.
- The VLM stays advisory for all of Phase 1 regardless.

### 5.7 Data contracts

**`StageResult`** = rev 1 + `character_id`, `wardrobe_mode`, `pose_id`, `experiment: ExperimentRef | None`, `filename_prefix`, `endpoint_id`. **`gpu_seconds`** = wall time from submit to outputs, **including queue wait and cold model load**. Budget medians therefore exclude each session's first stage (B6).

**Files per stage (`output/runs/<run_id>/`):**
- `run.json`
- `<idx>_<name>.stage.json`: resume state (B1)
- `<idx>_<name>.workflow.json`: written before submit
- `<idx>_<name>.meta.json`
- `<idx>_<name>.qa.<evaluator_version>.<thr8>.json`: immutable per evaluator/threshold version (B2)
- `<idx>_<name>.qa.json`: copy of the latest
- `<idx>_<name>.png`

**`meta.json`** = rev 1 + top-level `character_id`, `wardrobe_mode`, `pose_id`, `"experiment": {"id", "arm", "pair_key"} | null`, `filename_prefix`, `endpoint_id`, and `runtime.comfy_lock_sha256`, `runtime.pulid_fork`. Explicit prompt text **is** in `stage_spec` (fine: gitignored output and DB) and must never reach tracked fixtures.

**`qa.*.json`** = rev 1 + `reference_sha256` in context, `expected_metrics: [...]` for the wardrobe_mode, and per-metric `edges: "inclusive"`.

**Aggregation (C8, AG-01/02/03):**
- Precedence: **`fail` (calibrated ∧ gating) > `incomplete` > `warn` > `pass`**.
- `incomplete` if any gating metric is `error`, **or** any expected metric is missing, **or** all metrics are `skip`.
- Only `KeyboardInterrupt`/`asyncio.CancelledError` propagate from a metric. Every other exception becomes `error` with type and message.

**`configs/qa_thresholds.json`** rejects `calibrated: true` on any metric unless it carries `n_labelled`, `n_pos`, `n_neg`, `false_fail`, `false_pass`, `holdout_agreement`, `ci`, `reference_sha256` (where relevant), `labelled_at` (AG-04). Validated by a Pydantic model at load.

**`configs/experiments.json`** (tracked): `{id: {description, arms: {arm: description}, created_at}}`. Winners are **labels** (`field = "preset_winner"`). `winning_presets` is a view, not a table.

**Ledger: normative DDL = `2026-12-14-phase1-ledger-ddl-draft.sql`** (sql-schema-expert). Contract points this spec relies on:
- derived and rebuildable;
- `qa_metrics`/`qa_reports` keyed `(image_sha256, evaluator_version, thresholds_sha256)`, so history is never overwritten;
- `pod_sessions` has `ended_at_source` and nullable `billed_usd`; spend queries report `unknown_end` sessions separately at a `cap_usd` worst case;
- `down()`/`reap` reconcile against the API;
- canonical lowercase hyphenated UUIDs, CHECKed;
- `pod_sessions.jsonl` lines carry a monotonic `seq` (event key = sha256 of the line);
- legacy sidecars (hero5 and earlier: `hero` vs `name`, no schema_version or run_id) ingest as **legacy rows with deterministic synthetic ids** (uuid5 of path + sha256), with wardrobe_mode/pose_id from the **human-authored map** `configs/legacy_render_map.json`, never from prompt-text heuristics (LG-03/04);
- **`rebuild` reads and never writes `labels.jsonl` or `pod_sessions.jsonl`** (LG-07);
- test: every generated/virtual column is non-NULL for the recorded H6 meta (catches wrong JSON paths such as `$.pulid.weight`, `$.sampler.*`, `$.face_detailer.denoise`);
- the opener asserts SQLite ≥ 3.38;
- `.gitignore` gains `*.db-wal`, `*.db-shm`.

**Non-derivable inputs and their backup (B4):** `labels.jsonl` and `pod_sessions.jsonl` live in **`$MW_STATE_DIR`** (default `~/Library/Application Support/machine-witchcraft/`, outside `output/`, covered by Time Machine if enabled; confirm in N2). `configs/experiments.json` is tracked in git. `pipeline.py ledger backup` copies the state dir to a timestamped tarball under `$MW_STATE_DIR/backups/`.

### 5.8 Contact sheets

As rev 1, plus:
- HTML-escape all text;
- group HF by `scale_factor`;
- show "pre-screen not run";
- show `unknown_end` cost rows;
- show the experiment/arm columns when present.

### 5.9 Pillar 2 failure modes

As rev 1, plus:
- grain/JPEG/resolution false passes → 5.3;
- a metric that never ran → `expected_metrics` ⇒ incomplete;
- recalibration overwriting history → versioned qa files and keys;
- labels lost → state dir + backup.

### 5.10 Calibration protocol (normative; ~40 images, ~30 min of Ray's time, only images Ray looks at)

| Set | n | Composition |
|---|---|---|
| Identity | 14 | 8 persona_1 across the score range (4 above 0.40, 4 in 0.12-0.30), 3 turned-head/small-face, 3 deliberate negatives (wrong face pasted onto a persona_1 body) |
| Skin | 12 | K good, L over-textured, denoise 0.28/0.19 pair, plus 2 positive controls (grain-added and JPEG-q75 copies of a good image), the rest from recent renders |
| Nude/clothing | 8 | H5, 2 known "underwear came back", 2 clean nudes, H6 draped, 1 clothed, 1 spare |
| Pose | 6 | renders, plus each skeleton judged from its skeleton PNG |

**Per image, Ray records** `identity_ok (y/n/unsure)`, `face_pasted`, `skin (plastic/good/over-textured)`, `underwear_or_clothing_leak`, `pose_followed`, `mask_ok` (judged from the debug mask overlay that `qa --debug-masks` writes). `unsure` is excluded from threshold derivation and its rate is reported.

**Derivation (`pipeline.py qa calibrate`; proposes values, never writes them):**

| Metric | Rule |
|---|---|
| identity SAME | the score above which ≥ 95% of `identity_ok=y` fall |
| identity DIFFERENT | the score below which no `y` label falls (Wilson CIs) |
| HF band | the interval holding the `good` labels, with the grain/JPEG controls falling **outside** it or excluded by the format/grain checks; otherwise not promotable |
| leak | midpoint of the largest gap between clean and leaking; no gap → stays advisory |
| pose | from the followed / not-followed split |

Provenance (n, class balance, CIs, `reference_sha256`) is written into `qa_thresholds.json` by a human-reviewed commit.

**Promotion to `gating ∧ calibrated` requires all of:**
- ≥ 10 positives **and** ≥ 10 negatives for the metric;
- false-fail ≤ 10% and false-pass ≤ 10%;
- agreement on a 50/50 held-out split;
- the controls behaving as designed;
- a re-run after every reference or parser change.

Expected outcome at n=40: identity and leak likely qualify; the HF band and pose likely stay advisory until a second session. **Promotion of any metric requires the explicit "labelled calibration complete" approval line in section 12.**

---

## 6. Python environment and an honest Iron Gate (Inc 0)

- `pyproject.toml`: `[project] name, requires-python = ">=3.14,<3.15"` + dependency groups. `.python-version` = `3.14`. **Discard the dirty `uv.lock` diff** and run `uv lock` under 3.14.
- The CI install = `requirements.txt` only. `requirements-parser.txt` (torch) and `requirements-face.txt` are **never** installed in CI. A test asserts that local and CI resolve the same `requirements.txt` set (CI-06).
- **ruff**:
  - `extend-exclude = ["scratch","archive","experiments","capybara_3d"]`;
  - fix `tools/` (5 DTZ005) and delete `mcp_creative_server.py`;
  - `select` adds `T20, PGH, BLE, S110, ASYNC, PT` (CI-03), with `per-file-ignores` allowing `T20` (print) in the CLI entry scripts (`*_from_json.py`, `enrich_prompt.py`, `pipeline.py`, `tools/*`), never in `agent/`.
  - **Format:** one pure-format commit (`ruff format .`, nothing else) lands first; then the gate runs `ruff format --check .` (CI-11). There is no "changed scope".
- **mypy** `files` = `agent`, `pipeline.py`, the four runners and `enrich_prompt.py` (backend-dev measured 0 errors on this scope). Per-module overrides replace the global `ignore_missing_imports` (CI-04).
- **pytest**: `--strict-markers` (CI-02); `-W error::RuntimeWarning` (catches unawaited coroutines under `asyncio_mode=auto`, CI-05); and a conftest hook that **fails the run on any skip not listed in `tests/allowed_skips.txt`** (CI-01; today `test_garment_regions.py:534,545` skip on a missing asset, so those are slow-marked or allowlisted with a reason).
- **Coverage baseline (CI-08):** before deleting World-1, record the passing test count and `pytest --cov=agent` line coverage in `docs/ci_baseline.md` (committed with Inc 0). Deletions may lower the count only by the deleted tests.
- `tools/ci.sh` = `ruff check . && ruff format --check . && mypy && pytest -m "not slow" --strict-markers -W error::RuntimeWarning`. `.github/workflows/ci.yml` runs the same script on 3.14.

---

## 7. Migration plan

### 7.0 Inc 0 commit order (blocked on N1, Ray's commit policy)

Each commit is gate-green at its own boundary where possible; commit 2 is the first that must be fully green.

| # | Content | Notes |
|---|---|---|
| 1 | Pure `ruff format .` | no logic |
| 2 | Python 3.14 metadata, regenerated `uv.lock`, `tools/ci.sh`, ruff/mypy/pytest config, `.gitignore` += `prompt_*.json`, `*.db-wal`, `*.db-shm`, coverage baseline doc | |
| 3 | Graph/runner/tests working-tree changes | **including the `patch_model_sampling_dims` guard (default False) as its own commit 3b**, with a test per state |
| 4 | `enrich_prompt.py` + tests | |
| 5 | The four `*_from_json.py` runners, `pipeline.py`, `agent/field_coverage.py`, `agent/meta_commentary_lexicon.py` + tests | |
| 6 | World-1 deletions (4.7) | |

**Never committed:** `prompt_studio.json`, `prompt_persona2_skirt.json` (now gitignored via `prompt_*.json`), `scratch/`, the hero5 `*.workflow.json` (fixtures get placeholder prompts), `witchcraft.db*`, `capybara_3d/`, `reports/`, `research_notes/`.

**Fine to commit:** docs/specs, `TODO.md`, `docs/OPERATOR_GUIDE.md`.

**N1 for Ray:** `characters/persona_1.json` and `prompt_persona2.json` are already tracked, and their diffs add explicit descriptors.

### 7.1 Increments (shippable order)

| Inc | Scope | Depends on | Rollback |
|---|---|---|---|
| **0** | 7.0 above | N1 | revert per commit |
| **0.5** | `ComfyUIClient` hardening (3.4): status parsing, typed errors, transport retries, submit error typing, endpoint-keyed upload cache, `system_stats()`, logging | 0 | revert (backward-compatible additions) |
| **1** | `docker/` + image CI | **P-1, P-2, P-3** (real stock pod + CPU-pod registry pull) | keep the stock-image flow; volume untouched |
| **2** | PodManager + RunPodAPI + **SSHExec + SSHTunnel** + state dir/locks/jsonl + `pod up/down/status/reap/keepalive/tunnel` + global kill switch. Superseding `tools/start_comfy_relay.sh` and AGENTS.md rule 2 happens here. **Ship-blocked on Check F.** | 0.5, 1 | stop using the verbs; the old relay script is still in git history |
| **3** | `health.py` L1-L3 + recovery ladder + `find_outputs` + run-level breaker | 2 | revert |
| **4** | QA metrics + `qa`/`label`/`calibrate` CLIs + debug masks | 0 (parallel with 1-3) | delete the verbs |
| **5** | Ledger (sql-schema-expert DDL) + ingest/rebuild/verify/backup + legacy map + contact sheets | 4 | delete `ledger.db` |
| **6** | Vision critic | 4 | config flag off |
| **7a** | Verbatim moves + explicit shim + name-list test | 0 | revert (commit alone) |
| **7b** | NodeAllocator + face-path/clone migration + strict freeze tests | 7a | revert (commit alone) |
| **7c** | New builders (PuLID main + face-path knob, img2img, set_unet, detailers by detector, split encode, WL `canonicalize`) | 7b | revert (commit alone) |
| **8** | Recipes, invariants, catalog, experiments, `run_stage`, runner, `stage.json`/`run.json`, `render [--resume] [--keep-pod]`, golden parity (H6 + hero5 with waiver) | 3, 5, 7c | `scratch/` still present |
| **9** | Delete `scratch/wave1/`; CLAUDE.md, AGENTS.md, README | 8 + P1-T7 | revert |

**Parallel tracks:** {0.5 → 1 → 2 → 3} and {4 → 5 → 6} and {7a → 7b → 7c}. They converge at 8. `pipeline.py`'s verb table is merged serially. One owner per file while tracks run (risk 5).

### 7.2 Per-increment tests

Rev 1's table stands, extended by the matrix: **every S1 row of the adversarial matrix for the increment's area is an acceptance test.** Mapping:

| Inc | Matrix rows |
|---|---|
| 0 | CI-* |
| 0.5 | RL-*, TN-* (client side) |
| 2/3 | PM-*, TN-*, RL-* |
| 4 | ID-*, HF-*, LK-*, PS-*, PA-*, AG-* |
| 5 | LG-* |
| 6 | VC-* |
| 7-8 | GR-* |
| real-pod | RP-* |

Additions not in rev 1:
- **0.5:** recorded `/history` fixtures for success, `execution_error`, `execution_interrupted`, cached-empty and no-status cases; a test that no log record contains `current_inputs`/`traceback` content.
- **1:** the `extra_model_paths` + symlink folder-resolution test; the injector-inputs-vs-`object_info_locked.json` test; the single-onnxruntime check.
- **7a:** the shim name-list test. **7b:** strict-freeze + worst-case combination. **7c:** WL property tests.
- **8:** golden parity for both H6 and hero5 (waiver), flag-off path.

### 7.3 Experiments

- **E1:** rescore H1-H6.
- **E2:** face-morph A/B. Arms: FD in both stages (parity recipe with waiver) / H6 baseline / H6 + `FaceDetailerSpec.pulid` (waiver) / no FD. Ray Q10: H6 is the baseline.
- **E3:** model-sampling dims on/off.
- **E4:** split encode on/off.

All are registered in `configs/experiments.json`, with `pair_key` = seed + pose.

---

## 8. Real-pod tests

**Checks A-J (backend-dev):** every one runs on a **CPU pod (~$0.06/hr)** unless marked GPU. Each records the raw JSON response as a test fixture, with secrets redacted.

| Id | Check | Pass criterion |
|---|---|---|
| A | create + get: capture full request/response JSON | field names in 3.2 confirmed or corrected in code before merge |
| B | name filter + duplicate names allowed? | documented; flock relied on if duplicates allowed |
| C | multi-GPU priority list + the **no-capacity error body** (GPU-type request, nothing created) | `NoCapacityError` parses it |
| D | network volume forces the datacenter | create with a mismatched DC fails as documented |
| E | DELETE semantics + 404 polling | `down()` loop terminates correctly |
| F | **in-pod key self-terminate** (pod-scoped `RUNPOD_API_KEY`; then the `MW_POD_API_KEY` secret fallback) | pod gone via its own call. **Inc 2 ship-blocker.** |
| G | private GHCR pull with `containerRegistryAuthId`; bad credential fails cleanly | pull OK / clean failure, nothing left billing |
| H | direct TCP SSH with the key via `MW_SSH_PUBKEY`; no-key boot keeps sshd down and the watchdog alive | as stated |
| I | no public HTTP ports; `IP:8188`, `IP:8189` unreachable | refused/timeout |
| J | tini PID 1; SIGTERM propagates; supervisor PID file correct | clean shutdown in logs |

**Then the GPU tests (A40, each session capped at $1):**

| Id | Test |
|---|---|
| P1-T1 | image boot, L3 complete, `onnxruntime.get_available_providers()` includes `CUDAExecutionProvider`, offline render after priming |
| P1-T2 | GPU fallback + boot-timeout + price-check terminate |
| P1-T3 | kill the tunnel mid-render; **no** `/free` or kill happens (TN-05) |
| P1-T4 | idle and deadline with the Mac offline |
| P1-T5 | PuLID corruption: Step 1 vs Step 2 |
| P1-T6 | parity old vs new image |
| P1-T7 | full H6 recipe + the E2 arm-3 face-path PuLID knob + VRAM/co-residency data |

Plus **RP-01..RP-08** from the matrix, notably:
- RP-04: the deadline kills a busy pod;
- RP-05: two concurrent `up` → one pod;
- RP-06: container restart near the cap;
- RP-07: `reap --dry-run` on the real account lists only managed orphans and never the training volume's 3 pods.

Total budget ≈ $3.

---

## 9. Cross-cutting rules

As rev 1, plus:
- the ruff rules in section 6 enforce no print in `agent/`, no bare or blanket except, and no `except: pass`;
- `current_inputs`/`traceback` from ComfyUI are never logged;
- explicit prompt text never enters tracked files (fixtures use placeholders; `prompt_*.json` gitignored);
- remote commands use argv lists (`shlex.join`), never strings built from data;
- secrets (`RUNPOD_API_KEY`, `MW_POD_API_KEY`, the PAT) never appear in jsonl, meta, logs or exceptions (tested).

---

## 10. Decision log

D1-D16 as rev 1, amended as follows.

| # | Amendment |
|---|---|
| D1 | Private GHCR (Ray Q5). Builds on GitHub Actions only. Pins harvested from a freshly installed, PuLID-validated pod. |
| D3 | Disposable pods; plus the protected training pods and volume are never touched. |
| D9 | Allocator scope unchanged; the freeze test is now strict per injector. |

New decisions:

| # | Decision | Alternatives | Why |
|---|---|---|---|
| D17 | Budget = **absolute deadline** from the worst-case price, tightened in-pod from the real `costPerHr` | uptime cap from the create-response price (rev 1) | Rev 1 was circular (price unknown at create), ignored image-pull time and reset on container restart |
| D18 | **Resume state is file-first** (`stage.json`, `run.json`); the ledger only indexes | ledger as the resume store (rev 1) | The ledger is derived; deriving resume state from a derived store loses runs |
| D19 | **QA results are immutable per (evaluator, thresholds)** | overwrite on recalibration | Calibration history is the evidence trail |
| D20 | Non-derivable state lives in `$MW_STATE_DIR` outside `output/` | `output/labels.jsonl` (rev 1) | `output/` is gitignored and periodically archived; labels are irreplaceable |
| D21 | `canonicalize` = WL refinement | sort by literal inputs | ties on identical-literal nodes made parity vacuous |
| D22 | Face-path PuLID lives on `FaceDetailerSpec` with its own waiver | flag on `PulidSpec` (rev 1) | rev 1 made E2 arm 3 unbuildable under `single_pulid` |
| D23 | Only `aspect_match` and `frame_margin` block pre-render | all four rules block | the other rules come from n≈2 and would block intentional poses |

---

## 11. Risks and open questions

### 11.1 Top risks: the five ways Phase 1 could ship green yet wrong (qa-tester)

1. **The identity gate passes a morphed face** (largest-face rule, small faces, wrong reference, uncalibrated short-circuit). *Mitigations:* PuLID self-grading avoided by buffalo_l, `face_count`/`face_px` guards, reference-keyed thresholds, a 5-condition short-circuit, the stated blind spot plus advisory pasted-face signals.
2. **An HF number that rewards grain, JPEG or resolution.** *Mitigations:* format/resolution/grain checks, positive controls, promotion only with controls behaving correctly.
3. **A golden parity test that blesses a wrong graph.** *Mitigations:* WL canonicalisation plus property tests, two goldens (H6, hero5 with waiver), parity on the flag-off path, injector inputs checked against locked `object_info`.
4. **A billed pod left alive** (wrong price in the cap, uptime counted from container start, restart resetting the cap, Mac-sleep monotonic undercount, two-terminal `up` race, watchdog key unable to terminate). *Mitigations:* absolute worst-case deadline, wall-clock budget, flock, Check F ship-blocker with a secret fallback, global kill switch, account spend limit (Q11).
5. **An Inc 0 CI that is green by omission** (silent skips, Any-typed QA layer, lint not enforcing the rules, missing awaits, deleted tests lowering coverage). *Mitigations:* skip allowlist, strict markers, `-W error::RuntimeWarning`, `disallow_any_unimported` on `agent.qa`, extended ruff rules, a committed coverage baseline.

Secondary risks (from rev 1): the image may not reproduce validated outputs (P-1/P-2 + P1-T6); CA-MTL-1 capacity with no fallback (Ray accepted, Q4); the moving baseline and concurrent agents (one owner per file); co-residency unmeasured; licensing.

### 11.2 Open questions: still Ray's

| Id | Question |
|---|---|
| **N1** | **Commit policy** (blocks Inc 0). Approve the 7.0 policy: never commit `prompt_studio.json`/`prompt_persona2_skirt.json`/`scratch/`/recorded workflows; gitignore `prompt_*.json`. And decide on the **already-tracked** `characters/persona_1.json` and `prompt_persona2.json`, whose diffs add explicit descriptors, which conflicts with the intent of commit 0a4580d: (a) commit as-is, (b) untrack both and keep a sanitized tracked template, or (c) commit only non-descriptor fields. |
| **N2** | State dir: OK with `~/Library/Application Support/machine-witchcraft/` for `labels.jsonl` and `pod_sessions.jsonl`, and is Time Machine actually enabled? If not, should `ledger backup` also push to a private location of your choice? |
| **N3** | `agent/prompt_builder.py` + `prompt_lexicons.py`: delete (only a test uses them) or keep for the future composer? |

Ray actions (not decisions): create the GitHub PAT (`read:packages`) and register it in RunPod; set the account spend limit (Q11); run the 30-minute labelling session after Inc 4.

---

## 12. Sign-offs

| Reviewer | Status | Remaining condition |
|---|---|---|
| backend-dev | Sign-off with changes → **resolved in rev 2** (section 13 A1-A15 + "also missed") | Checks A-E recorded before `HttpxRunPodAPI` merges; Check F before Inc 2 ships |
| sql-schema-expert | Sign-off with changes → **resolved in rev 2** (B1-B7); owns the DDL draft | Final DDL review at Inc 5 against the revised meta/qa contracts |
| qa-tester | Sign-off with changes → **resolved in rev 2** (C1-C12 fixed in the spec; C13-C26 reflected and tracked as matrix rows) | Matrix S1 rows are acceptance tests per increment |
| code-architect | Owns D1-D23; re-reviews any interface change in 3.2/4.4/5.7 | — |
| **Ray: "labelled calibration complete"** | **Required before any metric flips to `calibrated: true`** | per 5.10 |

---

## 13. Sign-off resolutions (changelog, rev 1 → rev 2)

| Item | Source | Resolution |
|---|---|---|
| Shim `import *` | backend-dev A1 | **Accepted.** Explicit re-exports + `__all__` + script-generated name-list test + monkeypatch grep (4.1). |
| Volume paths / hard-coded `models_dir` | backend-dev A2 | **Accepted.** `/workspace/runpod-slim/ComfyUI`; yaml **and** models symlink; never symlink `custom_nodes`; nothing baked under `/workspace`; folder-resolution test (3.1). |
| `patch_scalars` already unflagged | backend-dev A3, qa C7 | **Accepted.** Section 0 corrected; Inc 0 commit 3b adds the guard (default False) with per-state tests; parity on the flag-off path (4.3, 7.0). |
| uv.lock / format / baseline numbers | backend-dev A4 | **Accepted.** Dirty lock diff discarded, regenerated under 3.14; pure-format commit first, then `ruff format --check .` (no "changed scope"); measured numbers in section 0. |
| Transport retry list | backend-dev A5 | **Accepted** (3.4.2). |
| `wait()` status details, no logging of inputs/traceback, `ComfyUISubmitError` | backend-dev A6 | **Accepted** (3.4.1/3). The cached-empty case gets its own error type. |
| `/history` loss on restart; `SSHExec` undefined | backend-dev A7 | **Accepted.** Deterministic `filename_prefix` + `find_outputs`; `SSHExec` specified in Inc 2 (3.2, 3.3, 4.5). |
| Upload cache identity; no prompt_id dedupe | backend-dev A8 | **Accepted.** Endpoint-keyed cache, cleared on recovery; the single LoadImage retry exception; conservative submit default (3.3, 3.4). |
| `MW_MAX_UPTIME_S` circularity | backend-dev A9, qa C1 | **Accepted, generalized** into D17: absolute `MW_DEADLINE_EPOCH` from the worst-case price, tightened in-pod, anchored to the API's `createdAt`. |
| SSH key / tini / `/run/mw` / no http ports | backend-dev A10 | **Accepted** (3.1). |
| In-pod key unproven | backend-dev A11 | **Accepted.** Check F first on a CPU pod; restricted-key RunPod-secret fallback specified (3.2). |
| PuLID fork + patch + core diff pins | backend-dev A12 | **Accepted** (P-2, `object_info_locked` test). |
| Allocator / clone only with detailers present | backend-dev A13 | **Accepted** (4.2). |
| Impact-Pack install.py, single onnxruntime, freeze precondition | backend-dev A14 | **Accepted** (P-1, 3.1, P1-T1). |
| Increment restructure | backend-dev A15 | **Accepted.** Inc 0.5 added; SSHExec + tunnel moved into Inc 2; Inc 1 blocked on P-1..P-3; 7a/7b/7c separate commits (7.1). |
| GH-Actions-only build, known_hosts, jsonl locking, `system_stats()`, `up()` sequence, kill switch, relay script validity, unverified REST names, Checks A-J, client-side-only idempotency | backend-dev "also missed" | **Accepted** (3.1, 3.2, 3.4.5, section 0, section 8). `startSsh` explicitly banned. |
| Resume state outside the ledger | sql B1 (blocker) | **Accepted** as D18: `stage.json` + `run.json`, atomic writes (4.5). |
| qa history overwrite | sql B2 (blocker) | **Accepted** as D19: `qa.<ev>.<thr8>.json`, new keys (5.7). |
| pose_id/character/wardrobe/experiment fields | sql B3 (blocker) | **Accepted.** Fields added; `configs/experiments.json`; winners as labels; `winning_presets` a view. |
| Non-derivable inputs + backup | sql B4 | **Accepted, with a location choice** (D20): `$MW_STATE_DIR` outside `output/` + `ledger backup`. The exact path / Time Machine status is **N2** for Ray. |
| Unknowable cost | sql B5 | **Accepted** (`ended_at_source`, `billed_usd`, `unknown_end` reporting). |
| seq, UUID form, gpu_seconds definition, stage_name vocab, legacy map, virtual-column test, gitignore wal/shm | sql B6 | **Accepted** (5.7, 4.4). |
| Commit policy | sql B7 (relayed) | **Accepted as the recommended policy and commit order** (7.0). The final decision on the already-tracked explicit files is **N1** (Ray). |
| Budget anchoring / restart reset / price enforcement | qa C1 | **Accepted** (D17; post-create price check). |
| `up` race, adoption criteria, liveness, `down()` failure, shielding | qa C2 | **Accepted** (3.2 sequence, flock, session lock + heartbeat, marker file, `asyncio.shield`). |
| Identity short-circuit guards, small/multi faces, reference keying | qa C3 | **Accepted** (4.5, 5.2). |
| E2 unbuildable; FaceDetailer counting | qa C4 | **Accepted.** Knob moved to `FaceDetailerSpec.pulid` with its own waiver (D22); counting face detailers by detector. |
| Vacuous freeze test | qa C5 | **Accepted** (strict per-injector rule + worst-case test). |
| `canonicalize` ties | qa C6 | **Accepted** (D21, WL + property tests). |
| Flag already violated; second golden | qa C7 | **Accepted** (Inc 0 3b; H6 golden + hero5 golden with waiver). |
| Overall aggregation | qa C8 | **Accepted** (precedence, `expected_metrics`, error propagation rule). |
| HF false-pass paths | qa C9 | **Accepted with one change:** lossy input is **warned and excluded from calibration**, not refused, so historical JPEGs can still be inspected. The "resize invariance" test is replaced by a scale-factor-pinning test (resolution is not neutral, as measured). |
| Leak edge cases | qa C10 | **Accepted** (belt excluded and reported, `error` on empty, torso-absorbed warn, `drape_coverage` cross-check). |
| Pre-render screen over-blocking | qa C11 | **Accepted, extended** (D23): only `aspect_match` + `frame_margin` block; `width_scale`/`body_profile` adopted; one shared `effective_keypoints()`. |
| Recovery destroying a running render; PID verify; run-level breaker; wall-clock budget; PuLID `/free` expectation | qa C12 | **Accepted** (3.3 trigger rules, 3.2). |
| C13 wardrobe converse / catalog / carriers | qa C13-26 | **Changed:** catalog membership and all-carrier checks are violations; the converse "nude requires the nude stack" is a **warning**, not a violation, because experiments legitimately test without it (e.g. the TODO "plain Flux without `remove_clothing_censors_v2`" test). |
| Trigger-word details | qa C13-26 | **Accepted** (idempotent compare; face-only trigger not applied and recorded; clip_l check after the prepend). |
| Adherence L/R swap, min joints, hallucinated visibility, aspect refusal, unmapped 14-17 | qa C13-26 | **Accepted** (5.5). |
| Watchdog short jobs, idle start, 401/403, deadline over activity | qa C13-26 | **Accepted** (3.2). |
| Submit never auto-retried without prompt_id; 400 never transport-retried | qa C13-26 | **Accepted** (3.4.3). |
| VLM property test, HTML escape, stricter κ bar | qa C13-26 | **Accepted** (5.6). |
| CI green-by-omission items CI-01..11 | qa C13-26 | **Accepted** (section 6). T20 is allowed in CLI scripts via per-file-ignores (the runners legitimately print). |
| Legacy sidecar ingest; rebuild never writes jsonl | qa C13-26 | **Accepted** (5.7). |
| `17.model` symmetric assertion, inclusive edges, calibrated-requires-provenance, buffalo_l-only architecture test, "pre-screen not run", RP-01..08, labelled-calibration approval line | qa C13-26 | **Accepted** (4.3, 5.3, 5.7, 2, 5.5, 8, 12). |
| Calibration protocol | qa (protocol) | **Accepted verbatim as normative 5.10.** |
| Top-5 "green yet wrong" risks | qa | **Accepted** as 11.1. |
| Ray decisions Q1-Q11 | Ray | Recorded in the header table; Q3 cleanup done, with the training volume and its pods added to `protected_*` config so reap can never touch them. |
