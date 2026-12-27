# Spec: Flux Union ControlNet — Pose Mode (Phase 1)

**Date:** 2026-09-16
**Author:** code-architect
**Status:** Approved for implementation (pending backend-dev feasibility sign-off per Feature-tier process)
**Supersedes:** the depth-mode Phase 1 design from the 2026-09-16 architect conversation (never written to disk). Depth mode remains the documented **fallback**, not parallel work — see "Fallback to depth mode".
**Depends on:** Phase 0 (graph-mutation refactor), already merged — `agent/workflow_graph.py` with `reserve()`, `apply_loras()`, `patch_scalars()`.
**Related:** `docs/experiments/EXP-001-flux-union-controlnet-pose-mode.md` (validates the approach; this spec defines how to build it). This spec is the "blocking implementation work" EXP-001 names in its Dependencies section.

---

## 1. Scope and non-goals

**In scope (Phase 1):**
- A job-level `ControlNetSpec` Pydantic model.
- An `apply_controlnet()` graph mutator in `agent/workflow_graph.py`, node ids `200-219`.
- `ComfyUIClient.upload_image()` so a local skeleton PNG can be referenced by a `LoadImage` node on the pod.
- Optional keyword-only `controlnet=` param on `FluxBackend.generate()`, plus `generate_from_json.py` config key and `witchcraft.py` CLI flags.
- Sidecar JSON records the ControlNet spec used (required by EXP-001 to map render → reference skeleton).

**Explicitly out of scope:**
- Depth-map authoring / preprocessing pipeline of any kind. No preprocessor nodes (`DWPreprocessor`, `DepthAnything`, etc.) are injected — the skeleton PNG is **pre-rendered and uploaded as-is**.
- Detail-region inpaint (node range `250-299`). Untouched.
- Multiple simultaneous ControlNets. One spec, one control stack. If a second is ever needed, `200-219` has room; do not generalize now (YAGNI).
- Any change to the FaceDetailer chain. See invariant in §5.
- Any change to LoRA behavior, `patch_scalars`, or the `0-99` template range.

---

## 2. Live-schema findings (resolved open questions)

These were verified against the running pod (`https://<POD_ID>-8188.proxy.runpod.net`, `GET /object_info`, 2026-09-16). Do not re-derive; do not guess.

### 2.1 Does Union-Pro need a mode-selector node? **Yes.**

The pod exposes **two** mutually incompatible union-type selector nodes:

| Node class | Source module | `type` options (ordered) |
|---|---|---|
| `SetUnionControlNetType` | `comfy_extras.nodes_controlnet` (core) | `auto, openpose, depth, hed/pidi/scribble/ted, canny/lineart/anime_lineart/mlsd, normal, segment, tile, repaint` |
| `SetShakkerLabsUnionControlNetType` | `custom_nodes.ComfyUI-KJNodes` | `auto, canny, tile, depth, blur, pose, gray, low quality` |

Both take `control_net: CONTROL_NET` and return `CONTROL_NET`. The `type` string selects a **control-mode integer index** baked into the model at training time. The two option lists are different orderings, so picking the wrong node silently sends the wrong mode index — the model still runs, produces plausible-but-wrong conditioning, and looks like "pose mode doesn't work."

**Decision: use `SetShakkerLabsUnionControlNetType` with `type="pose"`.** Its option ordering (`canny=0, tile=1, depth=2, blur=3, pose=4, gray=5, low quality=6`) matches Shakker-Labs `FLUX.1-dev-ControlNet-Union-Pro`'s documented control-mode indices. The core `SetUnionControlNetType` ordering is the InstantX/xinsir union convention and is **wrong for this checkpoint**. This node class is available on the pod because ComfyUI-KJNodes is installed — that is now a hard runtime dependency of the pose path and must be recorded in the pod provisioning notes.

The selector node is **not** unconditionally required: a single-mode ControlNet (e.g. a depth-only Flux ControlNet, the fallback path) must be wired loader → apply with **no** selector node. `ControlNetSpec.union_type = None` expresses that. This is the one branch in `apply_controlnet()` and it is what makes the depth fallback zero-new-code.

### 2.2 Which apply node? **`ControlNetApplyAdvanced`.**

Live schema:

```
ControlNetApplyAdvanced
  required: positive: CONDITIONING, negative: CONDITIONING, control_net: CONTROL_NET,
            image: IMAGE, strength: FLOAT(0..10, def 1.0),
            start_percent: FLOAT(0..1, def 0.0), end_percent: FLOAT(0..1, def 1.0)
  optional: vae: VAE
  outputs:  [CONDITIONING, CONDITIONING] named [positive, negative]
```

`ControlNetApply` (non-advanced) has no `start_percent`/`end_percent` and is therefore unusable — EXP-001 treats `end_percent` as a first-class independent variable. `ControlNetApplySD3` is for SD3-family latent-conditioned nets, not this. Do not use either.

**`vae` is optional and must be left unwired.** Union-Pro is a pixel-space ControlNet; the `vae` input exists for latent-conditioned nets (e.g. the AliMama inpaint controlnet). If ComfyUI rejects the submission with a missing-required-input `node_errors` payload (it will surface through `ComfyUIClient.submit`'s existing `ComfyUIError`), wire `vae: ["10", 0]` — that is the only sanctioned deviation, and it should be committed with a comment citing the observed error.

### 2.3 The negative-conditioning shape of this template

This is the non-obvious part of the graph. Both `configs/flux_api.json` and `configs/flux_api_pod.json` have identical topology:

- Node `22` is `BasicGuider`, which takes a **single** `conditioning` input, currently `["26", 0]` (the `FluxGuidance` output). This is a CFG-free Flux guider — there is no negative conditioning in the base sampling path at all.
- Node `40` is an empty-text `CLIPTextEncode`, used today only as the `negative` input of FaceDetailer nodes `43`/`44`.

`ControlNetApplyAdvanced` **requires** both `positive` and `negative`. Resolution: feed `positive: ["26", 0]` and `negative: ["40", 0]`, then rewire **only** node `22`'s `conditioning` to output slot 0 (positive) of the apply node. Output slot 1 (negative) is intentionally left dangling — ComfyUI prunes unreferenced outputs, and with a CFG-free guider a control-modified negative has no consumer. Do not invent a new empty-conditioning node; node `40` already exists in both templates and is exactly this.

### 2.4 Asset prerequisite

`GET /object_info/ControlNetLoader` currently reports `control_net_name: [[]]` — **the pod has zero ControlNet checkpoints installed.** The Union-Pro `.safetensors` must be downloaded into the pod's `models/controlnet/` before any render. Failure mode is well-behaved: ComfyUI rejects the prompt with `node_errors`, which `ComfyUIClient.submit()` already raises as `ComfyUIError`. Do not add a pre-flight check for this — the existing error path is sufficient and a pre-flight adds a round trip per job.

---

## 3. `ControlNetSpec` — `agent/models.py`

Placed immediately after `LoraSpec` (same job-level, character-agnostic, composable role; `agent/image.py` applies whatever it is given and has no opinion on provenance).

```python
class ControlNetSpec(BaseModel):
    control_net_name: str = Field(min_length=1)
    union_type: Literal[
        "auto", "canny", "tile", "depth", "blur", "pose", "gray", "low quality"
    ] | None = "pose"
    image_name: str | None = None
    image_path: Path | None = None
    strength: float = Field(default=0.75, ge=0.0, le=2.0)
    start_percent: float = Field(default=0.0, ge=0.0, le=1.0)
    end_percent: float = Field(default=0.8, ge=0.0, le=1.0)
```

Field contracts:

- `control_net_name` — ComfyUI-facing basename under the server's `models/controlnet/`, exactly as `LoraSpec.lora_name` is for `models/loras/`. Must be non-empty (`min_length=1`); an empty string produces a confusing server-side error.
- `union_type` — the `type` string passed to `SetShakkerLabsUnionControlNetType`. Default `"pose"` (this phase's whole point). `None` means "this is a single-mode ControlNet — inject no selector node", which is the depth-fallback shape. The `Literal` deliberately mirrors the KJNodes option list verbatim, including the space in `"low quality"`, so a typo is a validation error rather than a silent server-side failure.
- `image_name` — filename already present in the ComfyUI server's `input/` directory, referenced directly by the injected `LoadImage`. May include a subfolder prefix (`"mw_poses/mw_ab12cd34.png"`), which is how `LoadImage` addresses subfoldered inputs.
- `image_path` — local path to a skeleton PNG that must be uploaded before submit. The caller (`FluxBackend.generate`) resolves this to a server-side name via `ComfyUIClient.upload_image()` and uses the result.
- `strength` — default `0.75`, the midpoint of the researched 0.7–0.85 band. Upper bound `2.0` (not ComfyUI's 10.0) so EXP-001's `1.0` cell is reachable while a fat-fingered `10` is rejected.
- `end_percent` — default `0.8` per the over-bake guidance. This default is load-bearing; do not "clean it up" to 1.0.

Validators (`model_validator(mode="after")`, matching `LoraSpec._require_at_least_one_source` style):

1. `_require_exactly_one_image_source` — exactly one of `image_name` / `image_path` is set. Both set → `ValueError` (ambiguous which wins; unlike `LoraSpec`, there is no useful precedence story here because one implies an upload side effect and the other does not). Neither set → `ValueError`.
2. `_require_start_before_end` — `start_percent < end_percent`, strict. Equal is a no-op ControlNet that silently does nothing, which is worse than an error.

No `comfy_name`-style property. Name resolution for the image requires I/O (upload) and therefore cannot live on the model — it lives in `FluxBackend.generate()`. Keep `agent/models.py` I/O-free.

---

## 4. `apply_controlnet()` — `agent/workflow_graph.py`

Pure function, no I/O, no client. Mirrors `apply_loras()`: takes the workflow dict and a spec, mutates in place, calls `reserve()` for every injected id.

```python
def apply_controlnet(
    wf: dict[str, Any],
    cn: ControlNetSpec | None,
    image_name: str = "",
) -> str | None
```

- Returns the node id of the injected `ControlNetApplyAdvanced`, or `None` when `cn is None`.
- `image_name` is passed in already resolved (server-side filename). The function never looks at `cn.image_path` — that keeps the module I/O-free and keeps the "did we upload?" decision in one place. It defaults to `""` purely so the `cn is None` no-op case is callable without a meaningless placeholder argument; when `cn` is not None an empty `image_name` is a caller bug and must raise `ValueError`.
- `cn is None` → **return immediately, mutate nothing.** `FluxBackend.generate()` already guards this call (§7), so the branch is defense in depth — but it is the branch the byte-identity test targets directly, so it must exist.

No `from __future__ import annotations` is needed anywhere in this change: the repo runs Python 3.14 (PEP 649 lazy annotations), which is why `LoraSpec`'s existing `-> LoraSpec` self-reference works today. Follow the same style.

Node id allocation inside `200-219`:

| id | class_type | inputs |
|---|---|---|
| `200` | `LoadImage` | `{"image": image_name}` |
| `201` | `ControlNetLoader` | `{"control_net_name": cn.control_net_name}` |
| `202` | `SetShakkerLabsUnionControlNetType` | `{"control_net": ["201", 0], "type": cn.union_type}` — **injected only when `cn.union_type is not None`** |
| `203` | `ControlNetApplyAdvanced` | `{"positive": ["26", 0], "negative": ["40", 0], "control_net": [<"202" if selector injected else "201">, 0], "image": ["200", 0], "strength": cn.strength, "start_percent": cn.start_percent, "end_percent": cn.end_percent}` |

Node `203` keeps its id whether or not `202` is injected — a stable apply-node id is worth more than gapless numbering.

Rewire, exactly one edge:

```python
wf["22"]["inputs"]["conditioning"] = ["203", 0]
```

Required behavior and error contracts:

- Call `reserve(wf, node_id)` before every injection (`200`, `201`, optionally `202`, `203`). Collision → `ValueError` from `reserve()`, before any submit.
- Nodes `22`, `26`, `40` are template-owned prerequisites. If any is missing, raise `KeyError` via the existing `_patch` helper (use `_patch(wf, "22", "conditioning", ["203", 0])` rather than a raw subscript, so the missing-node error message is consistent with `patch_scalars`). Reuse `_patch`; do not write a second flavor of the same check.
- Update the module docstring's namespace table: `200-219` changes from "Reserved for a future ControlNet phase. Not implemented yet." to a description of the four ids above, noting `204-219` remain free.

### Aspect-ratio hazard (document in the docstring)

ComfyUI resizes the control hint to the latent dimensions itself, with a **center crop** when the aspect ratio differs. The downloaded skeleton pack is portrait (verified: `1_openpose.png` is 832×1136, `10_openpose.png` is 852×1136) while `FluxJobSpec` defaults to 1024×1024. Running a portrait skeleton into a square render silently crops the skeleton's head and feet and looks exactly like "pose mode doesn't work."

**Contract:** `apply_controlnet()` does **not** validate or correct this — it has no business resizing user assets, and the check would need image decoding in an I/O-free module. Instead: the docstring states the hazard explicitly, and EXP-001's render harness must set `width`/`height` to match the skeleton's aspect (e.g. 832×1136, or 896×1152 snapped to /64). Call this out in the docstring with the literal words "center-cropped" so the failure is greppable.

On the `_openpose.png` vs `_openpose-full.png` variant question EXP-001 leaves open: this is a caller-side choice with **zero** code impact — both are just a different `image_path`. Start with plain `_openpose.png` (body-only skeleton, canvas matches the pack's example renders). `-full` variants have a different canvas size (e.g. 1136×1551 for pose 1) and therefore a different aspect-match requirement, so do not mix variants inside one sweep cell.

---

## 5. ARCHITECTURAL INVARIANT: FaceDetailer must not be rewired

**Nodes `43` and `44` (`FaceDetailer`, face and hand respectively) keep `positive: ["26", 0]` — the pre-ControlNet `FluxGuidance` output. They must NEVER be rewired to node `203` or to any other ControlNet-modified conditioning.**

Why this is an invariant and not a preference: FaceDetailer crops a detected bounding box out of the full frame, upscales it to `guide_size` (512), and re-samples that tile. The control hint attached to ControlNet-modified conditioning describes a **full-frame** skeleton. Applied to a cropped-and-upscaled face or hand tile, the hint's spatial coordinates refer to nothing — the model is asked to place a whole-body skeleton inside a 512px face crop. The output is garbage: warped features, ghost limbs, or a detailer pass that actively fights the base render.

This will look wrong to a reader. Node `22` gets the ControlNet conditioning, nodes `43`/`44` do not, from the same source node `26` — it reads like an oversight and a future refactor will "fix" it. It is not an oversight. Guard it three ways:

1. An explicit comment in `apply_controlnet()` naming nodes `43`/`44` and this rationale.
2. A regression test that asserts the non-rewire (§8).
3. This section, cited by id in the commit message.

The same reasoning pre-emptively applies to the future detail-region-inpaint phase (`250-299`): any cropped-tile re-sampler gets pre-ControlNet conditioning unless someone does the work to author a correspondingly cropped control hint.

---

## 6. `ComfyUIClient.upload_image()` — `agent/comfy.py`

```python
async def upload_image(
    self,
    path: Path,
    subfolder: str = "mw_poses",
) -> str
```

Returns the server-side reference string to hand to a `LoadImage` node — `f"{subfolder}/{name}"` when `subfolder` is non-empty, else `name`.

**Content-hash naming and dedupe:**

1. Read `path` bytes. Compute `sha256(data).hexdigest()[:16]`.
2. Target name is `f"mw_{digest}{path.suffix.lower()}"`. Content-addressed: the same file always maps to the same server name, and two different files can never collide on a name.
3. Existence probe: `GET /view` with `{"filename": name, "subfolder": subfolder, "type": "input"}`. HTTP 200 → the identical bytes are already server-side; **skip the upload** and return the reference. HTTP 404 → proceed to upload. Any other status → `raise_for_status()`.
4. Upload: `POST /upload/image`, multipart with `files={"image": (name, data, "image/png")}` and `data={"type": "input", "subfolder": subfolder, "overwrite": "false"}`. `raise_for_status()`, then verify the JSON body contains a `name` key; if not, raise `ComfyUIError` with the body — consistent with `submit()`'s existing "HTTP 200 with an error body" handling.
5. Return the reference built from the **server-reported** `name`/`subfolder` in the response, not the locally computed one, so any server-side renaming is honored.

Error handling — non-negotiable:

- `FileNotFoundError` propagates from the read. Do not wrap, do not create placeholder files.
- Never `except: pass` around the existence probe. A 500 from `/view` is not "file absent"; it is a broken pod and must surface.
- No retry loop. The existing transport timeouts and the caller's error path are sufficient; retries here would hide a dying pod.

Because names are content-addressed, `overwrite=false` is correct: if the name exists, the bytes are identical by construction.

---

## 7. Call-chain wiring

This follows the LoRA pattern exactly; it is a confirmation, not a new design.

**`FluxBackend.generate()`** gains a keyword-only param after `loras`:

```python
async def generate(
    self,
    spec: FluxJobSpec,
    out_dir: Path,
    loras: Sequence[LoraSpec] = (),
    *,
    controlnet: ControlNetSpec | None = None,
) -> Path
```

Ordering inside `generate()`:

1. Load + deepcopy template (unchanged).
2. `apply_loras(wf, loras)` (unchanged).
3. If `controlnet is not None`: resolve the image name — `controlnet.image_name` if set, else `await self.client.upload_image(controlnet.image_path)` — then `apply_controlnet(wf, controlnet, image_name)`. The upload happens here, before `submit`, and its failure aborts the job.
4. `patch_scalars(wf, spec)` (unchanged).
5. Submit/wait/download (unchanged).
6. Sidecar: when `controlnet is not None`, add `sidecar["controlnet"] = controlnet.model_dump(mode="json")` **plus** `sidecar["controlnet"]["resolved_image_name"] = image_name`. This is what satisfies EXP-001's "reference skeleton → job mapping" requirement; without it the experiment cannot attribute a rating to a pose. When `controlnet is None`, add no key at all (sidecars for non-ControlNet renders stay byte-identical).

**Byte-identity requirement:** with `controlnet=None`, the submitted graph must be byte-identical to today's, and `upload_image` must not be called. `apply_controlnet`'s early return makes this structural rather than incidental — mirror the Phase 0 LoRA byte-identity proof with an equivalent test (§8).

**`generate_from_json.py`** — optional top-level `"controlnet"` key, parsed with the same shape as `extra_loras`:

```python
controlnet = ControlNetSpec.model_validate(config["controlnet"]) if "controlnet" in config else None
```

wrapped in the same `try/except Exception` → `raise ValueError(f"{config_path}: invalid 'controlnet': {e}")` pattern already used for `extra_loras`. Pass through to `generate(..., controlnet=controlnet)`. Absent key → `None` → today's behavior exactly.

**`witchcraft.py`** — add to the `image` subparser, all defaulting to `None`/the model default:

- `--controlnet-name` (str) — `control_net_name`; presence of this flag is what enables ControlNet at all.
- `--controlnet-image` (Path) — local skeleton PNG → `image_path`.
- `--controlnet-strength` (float), `--controlnet-start` (float), `--controlnet-end` (float).
- `--controlnet-type` (str, default `"pose"`; accepts `"none"` → `union_type=None` for the single-mode/depth fallback).

Build a `ControlNetSpec` only when `--controlnet-name` is given; error clearly if `--controlnet-name` is given without `--controlnet-image`. Let Pydantic produce the validation errors for everything else — do not re-implement range checks in argparse.

---

## 8. Test strategy

### `tests/test_models.py`
- `ControlNetSpec` with only `image_name` → valid; with only `image_path` → valid.
- Both image sources set → `ValidationError`. Neither set → `ValidationError`.
- `start_percent >= end_percent` → `ValidationError` (test both `>` and `==`).
- Defaults assertion: `strength == 0.75`, `end_percent == 0.8`, `union_type == "pose"`. These defaults are the researched operating point; a test failure here should make someone read §3 before changing them.
- `union_type=None` accepted; `union_type="openpose"` **rejected** (that is the core-node vocabulary, not the Shakker one — this test is the tripwire for §2.1 regressing).
- `strength` out of `[0.0, 2.0]` → `ValidationError`.

### `tests/test_workflow_graph.py`
Extend the existing minimal template fixture with nodes `22`, `26`, `40`, `43`, `44` (the current fixture in `tests/test_image.py` lacks `22`/`40`/`43`/`44`; both fixtures need them).

- `cn=None` → workflow dict compares equal to a pre-call deepcopy. Nothing injected, nothing rewired.
- `union_type="pose"` → nodes `200`, `201`, `202`, `203` exist with the exact class types and input wiring from §4's table; `202.inputs.type == "pose"`; `203.inputs.control_net == ["202", 0]`.
- `union_type=None` → node `202` **absent**; `203.inputs.control_net == ["201", 0]`; `203` still id `203`.
- `22.inputs.conditioning == ["203", 0]` after the call.
- **Regression guard (explicit, named, with a comment citing §5):**
  `test_apply_controlnet_does_not_rewire_facedetailer` — after `apply_controlnet`, assert `wf["43"]["inputs"]["positive"] == ["26", 0]` **and** `wf["44"]["inputs"]["positive"] == ["26", 0]`. This must be its own test function with a docstring stating why, not an incidental assertion inside a wiring test. It is the only thing standing between a well-meaning refactor and garbage output.
- `203.inputs` has no `vae` key (§2.2).
- `strength`/`start_percent`/`end_percent` are passed through verbatim, not rounded or clamped.
- Collision: a template that already contains `"201"` → `ValueError` naming `201`, nothing else injected.
- Missing node `22` (or `26`, or `40`) → `KeyError`.
- `cn` set but `image_name=""` → `ValueError`, nothing injected.
- `apply_loras` + `apply_controlnet` together: the LoRA chain terminals (`30.model`, `6.clip`) still point at the last LoraLoader, and `203.positive` still points at `26` — the two mutators do not interfere.

### `tests/test_image.py`
- `controlnet=None` → **byte-identity**: `json.dumps(captured[0], sort_keys=True)` equals the same dump from a run on the unmodified code path, and no `200`-`219` key exists. Mirror the existing `test_generate_empty_lora_stack_injects_nothing` shape. Also assert `client.upload_image` was **not** awaited.
- `controlnet` with `image_name` set → `upload_image` not called; `200.inputs.image` equals the given name.
- `controlnet` with `image_path` set → `upload_image` awaited exactly once with that path; `200.inputs.image` equals the mock's return value.
- `upload_image` raising → `generate` propagates and `client.submit` is never called.
- Sidecar contains `controlnet.resolved_image_name`; and for `controlnet=None`, the sidecar has no `controlnet` key at all.
- FaceDetailer regression guard repeated at this level against the captured submitted graph — the graph-level test proves the mutator, this one proves nothing downstream re-rewires it.

### `tests/test_comfy.py`
Uses `httpx.MockTransport` via the existing `_client_with_handler` helper — no new harness needed.

- Cache hit: `/view` returns 200 → no `POST /upload/image` request is recorded; returned reference is `"mw_poses/mw_<digest>.png"`.
- Cache miss: `/view` returns 404 → a `POST /upload/image` is recorded; assert the multipart body carries the content-hash filename and `overwrite=false`; return value built from the response's `name`/`subfolder`.
- Same bytes at two different local paths → identical returned reference (proves content-addressing, not path-addressing).
- `/view` returns 500 → raises `httpx.HTTPStatusError`, and no upload is attempted.
- Upload returns 200 with a body lacking `name` → raises `ComfyUIError`.
- Nonexistent local path → `FileNotFoundError`, no HTTP requests at all.

### Not tested
No test asserts anything about actual pose fidelity, model behavior, or image content — that is EXP-001's job, and it is human-rated by design. No live-pod integration test: the pod is ephemeral (see CLAUDE.md) and a test that needs it is a test that fails on Mondays.

---

## 9. Rollout and operations

**Deployment:** the feature flag is the parameter itself. `controlnet=None` is the default at every layer, so merging this changes nothing for existing jobs, and the byte-identity tests enforce that claim.

Order of operations:
1. Merge code with all tests green (Iron Gate: ruff + mypy + pytest before any review agent).
2. Download `FLUX.1-dev-ControlNet-Union-Pro` to the pod's `models/controlnet/`; confirm via `GET /object_info/ControlNetLoader` that `control_net_name` now lists it.
3. Confirm ComfyUI-KJNodes is installed on the pod (`SetShakkerLabsUnionControlNetType` present in `/object_info`) — verified present as of 2026-09-16, but pods are rebuilt.
4. One smoke render: one pose, one character, `strength=0.75`, `end_percent=0.8`, render dimensions matched to the skeleton's aspect.
5. Only then run EXP-001's full sweep.

**Observability:** no metrics system exists in this repo and none should be added for this. The observable surface is the per-render sidecar JSON, which after this change is self-describing enough to reconstruct any cell of the sweep. The pass/fail signal is EXP-001's rubric, recorded in a flat CSV keyed by `job_id`.

**Reversibility:** fully reversible. Remove the `controlnet=` argument at call sites and the graph returns to today's shape. No migration, no persisted schema change (sidecars are additive and read by humans).

---

## 10. Risks

- **Wrong union node (highest impact, silent).** Picking core `SetUnionControlNetType` sends mode index 1 (`openpose` in that list) where Shakker-Pro expects 4 (`pose`). Output is plausible garbage, not an error. Mitigated by §2.1, the `Literal` vocabulary, and the `"openpose"`-is-rejected test.
- **Aspect-ratio center crop (high impact, silent).** Portrait skeleton into a square render. Mitigated by the greppable docstring warning and the EXP-001 harness setting matched dimensions. If the first smoke render looks like a partial pose, check this before anything else.
- **ControlNet × identity-LoRA interaction.** Pose conditioning can fight the identity LoRA and drift the face. The correct lever is lowering `end_percent`, not lowering LoRA strength — EXP-001 is designed around exactly this and holds LoRA strength fixed. Do not tune LoRA strength during the sweep.
- **FaceDetailer rewire by a future refactor.** See §5. Mitigated by test, comment, and this document.
- **Pod asset drift.** Ephemeral pods lose `models/controlnet/` and custom nodes. Failure is loud (`ComfyUIError` on submit). Accepted.
- **Dangling negative output on node `203`.** Harmless today because the guider is CFG-free. If the template ever moves to `CFGGuider`, revisit — the negative branch would then need the ControlNet-modified conditioning from slot 1.

---

## 11. Fallback to depth mode

If EXP-001 rejects pose mode per its stated criteria (no cell reaching ≥8/11 at rubric 2, or the only passing cells showing identity drift), the fallback needs **no change to any code in this spec**:

- Set `union_type=None` and `control_net_name` to a depth ControlNet checkpoint → `apply_controlnet` skips the selector node and wires loader → apply directly.
- The only new work is the depth-map authoring step that produces the hint image, which is entirely upstream of `image_path`. That work gets its own spec.

If EXP-001 returns "inconclusive" (character-dependent split), escalate to code-architect before building anything — per EXP-001's own escalation rule.
