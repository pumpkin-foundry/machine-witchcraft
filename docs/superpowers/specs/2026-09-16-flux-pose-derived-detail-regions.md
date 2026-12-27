# Spec: Pose-Derived Detail-Region Bounding Boxes (Phase 3)

**Date:** 2026-09-16
**Author:** code-architect
**Status:** Approved for implementation (pending backend-dev feasibility sign-off per Feature-tier process)
**Depends on:**
- Phase 1 (ControlNet pose conditioning) — merged. `docs/superpowers/specs/2026-09-16-flux-controlnet-pose-mode-phase1.md`.
- Phase 2 (detail-region inpaint) — merged. `docs/superpowers/specs/2026-09-16-flux-detail-region-inpaint-phase2.md`. `DetailRegionSpec` and `apply_detail_regions()` are consumed unchanged by this phase; **nothing in `agent/workflow_graph.py` or `agent/models.py:DetailRegionSpec` is modified here.**

**Reserved namespace claimed by this phase:** node ids `220-229` (a new range, immediately after Phase 1's `200-219`), of which only `220` is used: the `LoadImage` that feeds a staged second-pass base image (§6.2). No workflow template changes. Apart from that one node, this phase is a *producer* of `DetailRegionSpec` values, not a new consumer of them.

**New runtime dependency:** `mediapipe` (see §3). This is the only new dependency and it is non-trivial — read §3.3 before agreeing to it.

---

## 0. Evidence log (read this first)

Every factual claim in this spec was measured on this machine on 2026-09-16, against the files actually on disk, in `.venv` (Python 3.14.4, macOS arm64). Where a number appears below, it was produced by running the code, not recalled. The measurement scripts were throwaway; the numbers are reproduced inline so a reviewer can re-derive them.

| Claim | How it was verified | Result |
|---|---|---|
| The pose pack ships no JSON keypoints | `find training/poses -name "*.json"` | zero matches. Confirmed: PNG + WebP only. |
| Each skeleton has a companion photo | `ls training/poses/some_good_poses/sgp-1.0/` | `{n}_example.webp`, `{n}_openpose.png`, `{n}_openpose-full.png`, `{n}_example.txt` for n=1..10. |
| Photo and skeleton share a coordinate space | Pillow `Image.size` on n=1,3,5,8 | `{n}_example.webp` size == `{n}_openpose.png` size exactly, all four. `1_openpose-full.png` is 1136x1551 vs photo 832x1136 — a *uniform* 1.3654x scale, so normalized coordinates still transfer. |
| MediaPipe detects poses in the photos | `PoseLandmarker` on n=1,3,5,8 | 1 pose each, shoulder/hip visibility 0.96–1.00. |
| MediaPipe detects nothing in the skeleton PNGs | `PoseLandmarker` on `3_openpose.png`, `3_openpose-full.png`, `8_openpose.png`, `8_openpose-full.png`, `1_openpose.png` | **0 poses, all five.** This is load-bearing — see §2.2. |
| MediaPipe landmarks agree with the pack's own skeletons | color-extracted joint centroids from `{n}_openpose.png` vs MediaPipe normalized coords | shoulders/knees agree within **0.005–0.02** normalized; hips within **0.045** (different anatomical landmark definition — see §4.4). |
| `mediapipe==1.0.1` is unusable here | installed it, ran `PoseLandmarker.detect()` | **hard process abort (SIGABRT)**, `DrishtiMetalHelper ... Check failed: service_ Service is unavailable`. Not catchable. Reproduced with `delegate=CPU` explicitly set. |
| `mediapipe==0.10.35` works here | same test | works, py3.14 arm64 wheel, correct landmarks. |

---

## 1. Scope and non-goals

### 1.1 The problem, stated from the observed failure

Phase 2 shipped and was end-to-end tested with a torso bbox and a hip bbox hand-authored by eyeballing one baseline render. Two artifacts appeared:

1. A melted/blurred smear where the rectangle's edge **crossed a raised arm/leg**.
2. A floating, disconnected strap fragment near the **collarbone**, at the rectangle's top edge.

Both are the same root cause: *a rectangle authored against one composition does not stay on clear skin when limb placement shifts.* ControlNet pins gross pose; it does not pin exact limb pixels. When a mask edge bisects a limb, the region sampler is asked to repaint "bare skin" across a boundary that is half arm — and it produces exactly the garbage observed.

The fix has two halves, and the second is as important as the first:

1. **Derive the rectangle from detected joints rather than eyeballing it** — so the box tracks a body instead of tracking one lucky render.
2. **Derive it from the image that will actually be inpainted, after a human has looked at that image** — so there is no guessing about where the limbs ended up. This is the *staged* two-pass flow (§6): render the pose-pinned base, look at it, derive regions from those real pixels, submit a second job that runs only the inpaint chain against that saved PNG.

Half 2 is the safety net. Half 1 narrows the odds; it does not eliminate them (§5.8).

### 1.2 In scope

- A new module `agent/pose_regions.py`: joint detection + bbox geometry. No ComfyUI, no GPU, no HTTP, no graph mutation.
- Two concrete derivations: **torso** and **hip/pelvis**.
- A `base_image` seam on `FluxBackend.generate()` + `apply_base_image()` in `agent/workflow_graph.py` (node `220`), so a second job can inpaint an already-rendered PNG (§6.2). This is the only production-code change outside the new module.
- `mediapipe` added to `requirements.txt`, pinned (§3.3).
- A model-asset fetch helper, `tools/fetch_pose_model.sh`.
- A `derive_regions.py` operator script (§6.3).
- `tests/test_pose_regions.py`, plus additions to `tests/test_workflow_graph.py` for `apply_base_image()`.
- **No** `generate_from_json.py` *derivation* shorthand in this phase — see §6.4, a deliberate argued decision, not an oversight. A `"base_image"` job-config key **is** in scope, since the staged flow is unusable without one.

### 1.3 Explicitly out of scope

- **Automating** the staged flow into a single command. The human-review checkpoint between pass 1 and pass 2 is the point (§5.8); a `--auto` flag that skips it defeats the design. Two explicit invocations, deliberately.
- A final low-denoise full-image harmonization pass after the region edits (§9, related future work).
- Non-rectangular / polygon / segmentation masks. `DetailRegionSpec.bbox` is a rectangle and this phase does not change that.
- Multi-person images. `num_poses=1`; more than one detected person is an error (§5.4).
- Face, hand, or tattoo-placement regions. Torso and pelvis only.
- Any change to `apply_detail_regions()`, `DetailRegionSpec`, or the workflow templates.

---

## 2. The mechanism decision, and the one that was rejected with evidence

### 2.1 Chosen: MediaPipe Pose Landmarker, run on the companion photo

`training/poses/some_good_poses/sgp-1.0/{n}_example.webp` is the photograph each skeleton was extracted from. MediaPipe's `PoseLandmarker` is a trained detector; it returns 33 landmarks already normalized to `[0, 1]` — the same space `DetailRegionSpec.bbox` uses — plus a per-landmark `visibility` score, which is a far better occlusion signal than any heuristic we could write.

Verified agreement with the pack's own skeleton renders (§0) means MediaPipe-on-photo and the skeleton the ControlNet consumes describe the *same* body position to within ~0.02 normalized. That cross-validation is the reason to trust this at all, and it is worth re-running if the pose source ever changes.

### 2.2 REJECTED: MediaPipe on the skeleton PNG (the dual-path idea)

A dual-path "accept either a skeleton PNG or a photo" API was proposed. **It does not work and must not be built.** Measured: MediaPipe returns **zero** poses on all five skeleton PNGs tested. It is trained on photographs; a stick figure on black is out of distribution.

Consequence for the API: `agent/pose_regions.py` accepts **a photographic image path**. Handing it a skeleton render is a caller error that surfaces as "no pose detected", and the error message must say so in those words (§5.1) — otherwise the first person to try it loses an hour.

### 2.3 REJECTED (but documented, because it is the escape hatch): color-matching the skeleton PNG

The original plan was to extract joint centroids from the skeleton PNG by matching the canonical OpenPose palette. This was investigated to conclusion rather than waved away, because if `mediapipe` ever becomes untenable (§3.3) this is the fallback, and the next person should not have to redo the work.

**What is true about it** (measured, contradicting the assumption that the palette is undocumented and anti-aliased):

- The pack's renders use the `controlnet_aux` / CMU palette exactly: joints are drawn at full intensity from the 18-colour list `[255,0,0], [255,85,0], [255,170,0], [255,255,0], [170,255,0], [85,255,0], [0,255,0], [0,255,85], [0,255,170], [0,255,255], [0,170,255], [0,85,255], [0,0,255], [85,0,255], [170,0,255], [255,0,255], [255,0,170], [255,0,85]` in COCO-18 keypoint order.
- **There is no anti-aliasing.** `3_openpose-full.png` contains 50 distinct colours total; `8_openpose-full.png`, 29. Joint discs are exactly 49 pixels (a radius-4 disc), exact-valued.
- Limb sticks are drawn at 0.6 alpha over black, so limb pixels land on `{51, 102, 153}` multiples and are trivially separable from full-intensity joint discs.

**Why it is still rejected** — a failure the palette research does not reveal, found only by running it:

> The `-full` variants reuse the **same 18 body colours** for the hand-skeleton bones. On `3_openpose-full.png`, matching the right-hip colour returns 73 pixels spanning 224px and a centroid of `(226, 713)`; the true hip, from the clean body-only `3_openpose.png`, is `(296, 687)`. The left-knee colour returns **828** pixels spanning 587px. Nose and neck are likewise contaminated.

`3_openpose-full.png` and `8_openpose-full.png` are precisely the files currently wired into the ControlNet path. Colour matching on the files we actually use would silently mislocate the hip by ~0.09 normalized and hand back a confidently wrong bbox — the exact failure mode this phase exists to eliminate. It is *correct* on the body-only `{n}_openpose.png` variants, and that is the shape any future fallback must take: **body-only renders only, never `-full`.**

### 2.4 Why not just widen the feather and hope

`feather` ramps alpha inward from the rectangle edge. It softens the seam; it does not move it. A feathered edge crossing a raised arm still applies partial denoise to arm pixels under a "bare skin" prompt, which is how you get a smear instead of a hard seam. Feather is cosmetic; edge placement is the fix.

---

## 3. Dependency: `mediapipe`

### 3.1 Pin

```
mediapipe>=0.10.35,<0.11
```

Append to `requirements.txt`. **Do not use `mediapipe>=1.0`.** Measured on this machine: `1.0.1` aborts the process with a C++ `CHECK` failure inside `DrishtiMetalHelper` during `PoseLandmarker` graph open. It is a `SIGABRT`, not a Python exception — `try/except` cannot contain it, and it will take down any process that imports and runs it. The `<0.11` upper bound is a deliberate wall against that, not lazy pinning.

### 3.2 Also add the transitive-but-directly-used libraries

`Pillow` and `numpy` are used directly by this module (and by existing session tooling) but appear in **neither** `requirements.txt` nor `pyproject.toml` today — they are present in `.venv` (Pillow 12.3.0, numpy 2.5.0) only by accident of something else having installed them. Relying on an accidental install is how a fresh clone breaks. Add explicitly:

```
pillow>=11,<13
numpy>=2,<3
```

### 3.3 The cost, stated honestly so the trade is made with eyes open

`pip install mediapipe` pulls `opencv-contrib-python`, `absl-py`, `flatbuffers`, and `sounddevice` — roughly 150–200 MB, including the full OpenCV the original design brief wanted to avoid. It is being accepted anyway because the alternative (§2.3) is measurably wrong on our actual files, and a trained detector with a visibility score is a materially better foundation than a colour heuristic. **This is the trade: a heavy dev-time dependency in exchange for not shipping a silently-wrong hip position.**

Mitigations that keep the cost contained:

- The import is **local to the detection function**, not module-level. `agent/pose_regions.py` must be importable — and its geometry half fully testable — on a machine with no `mediapipe` installed. This is not stylistic; §7 depends on it.
- Nothing on the generation hot path imports this module. It is an authoring-time tool.
- It never runs on the pod. Pure local CPU.

### 3.4 Model asset

The Tasks API requires an external model bundle; `mediapipe.solutions.pose` (the old one-liner API) **does not exist** in 0.10.35 — verified, `hasattr(mediapipe, "solutions")` is `False`. Use `mediapipe.tasks.python.vision.PoseLandmarker`.

- Model: `pose_landmarker_full.task` (float16), 9.0 MB.
- URL: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`
- Resolution order: the `model_path` argument, else `$MW_POSE_MODEL_PATH`, else `~/.cache/machine-witchcraft/pose_landmarker_full.task`.
- **Do not commit the 9 MB binary to git. Do not auto-download inside the library function.** A library call that silently fetches 9 MB over the network is a surprise in a test run and a hang on a plane. If the file is absent, raise `PoseModelNotFoundError` whose message contains the resolved path *and the literal curl command* to fix it.
- Ship `tools/fetch_pose_model.sh` doing exactly that fetch into the cache dir, idempotently. Add `.cache/` patterns to `.gitignore` if the coder chooses an in-repo cache instead — but `~/.cache` is preferred, so the asset is shared across clones.

---

## 4. `agent/pose_regions.py`

### 4.1 Why a new module and not `workflow_graph.py`

`agent/workflow_graph.py` is I/O-free graph mutation, and its module docstring says so. This is image analysis and coordinate geometry: it opens files, runs an inference engine, and never sees a workflow dict. Dependency direction is one-way and clean — `pose_regions` imports `DetailRegionSpec` from `agent.models` and nothing else from this repo. It must not import `agent.comfy`, `agent.image`, or `agent.workflow_graph`. No cycle is possible.

### 4.2 The three-layer split (this is the load-bearing structural decision)

```
detect_joints()      I/O + mediapipe.  Untestable without the model asset.
       ↓  dict[str, Joint]
joints_to_bbox()     pure math.        Fully unit-testable, zero dependencies.
       ↓  tuple[float,float,float,float]
derive_*_region()    thin composition. Returns DetailRegionSpec.
```

The seam between layer 1 and layer 2 is `dict[str, Joint]` — plain data. Every geometry rule, every padding default, every clamp, every degenerate-box rejection lives in layer 2 and is tested with hand-written dicts, no model file, no `mediapipe` import, no image. This is what makes the phase testable in CI. Do not collapse these layers.

### 4.3 Public surface

```python
JOINTS: Final[dict[str, int]]          # our own frozen name -> BlazePose index map
DEFAULT_MIN_VISIBILITY: Final[float]   # 0.5

@dataclass(frozen=True)
class Joint:
    name: str
    x: float          # normalized [0,1], origin top-left
    y: float
    visibility: float # [0,1]

class PoseDetectionError(Exception): ...
class PoseModelNotFoundError(PoseDetectionError): ...
class JointNotVisibleError(PoseDetectionError): ...
class DegenerateRegionError(PoseDetectionError): ...

def detect_joints(
    image_path: Path,
    *,
    model_path: Path | None = None,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> dict[str, Joint]: ...

def joints_to_bbox(
    joints: dict[str, Joint],
    *,
    x_names: tuple[str, ...],
    y_top_name: str,          # ... see 4.5 for why the geometry is not a plain min/max
    ...
) -> tuple[float, float, float, float]: ...

def derive_torso_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    joints: dict[str, Joint] | None = None,
    x_inset: float = 0.15,
    top_drop: float = 0.10,
    bottom_extend: float = 0.05,
    model_path: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec: ...

def derive_hip_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    joints: dict[str, Joint] | None = None,
    x_inset: float = 0.0,
    up_extend: float = 0.10,
    down_extend: float = 0.40,
    model_path: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec: ...
```

Notes on the surface:

- **Two named functions, not one generic `derive_region_from_joints(joint_names=...)`.** The generic form was considered and rejected: the two regions do not share a geometry (§4.5) — the pelvis box is *not* the bounding box of its joint set — so a generic signature would need a strategy parameter that only ever takes two values. That is a `Literal["torso", "hip"]` wearing a costume. Two functions, each with its own honest defaults, over the shared private `joints_to_bbox()`. Revisit if and only if a third region appears.
- `denoise` is required and has no default, mirroring `DetailRegionSpec.denoise` and for the same reason recorded there.
- `joints=` lets a caller run `detect_joints()` **once** and derive both regions from it. Without this, deriving torso+hip runs inference twice (~1s wasted, and two chances to disagree). When `joints` is given, `image_path` is not opened at all — but is still required, so it can be recorded in provenance (§4.7). If both are given, `joints` wins and no detection runs; document that precedence explicitly in the docstring.
- `**region_kwargs` forwards `feather`, `grow_mask_by`, `cfg`, `steps` to `DetailRegionSpec` untouched. This module has no opinion on them — with one exception it *must* voice in the docstring: **`grow_mask_by` re-inflates the derived rectangle by N pixels per side inside `_region_rect()` at apply time.** A box carefully inset off the arms and then grown by 16px is partly un-inset. For derived regions prefer `grow_mask_by` ≤ 4 and buy your soft edge with `feather` instead.

### 4.4 `JOINTS` — define our own index map

```python
JOINTS = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_hip": 23,      "right_hip": 24,
    "left_knee": 25,     "right_knee": 26,
}
```

Six entries, because that is all the two regions need. Do not transcribe all 33.

- Define it locally rather than importing a MediaPipe enum: the enum moved packages between 0.10 and 1.0, and layer 2 must not import `mediapipe` at all (§4.2).
- "left"/"right" are **the subject's** anatomical sides, mirrored relative to image space. This costs us nothing: both derivations take min/max over an unordered set, so the box is invariant to left/right labelling. Say this in the docstring so nobody "fixes" a mirror bug that does not exist.
- MediaPipe's hip landmark and OpenPose's hip landmark are different anatomical points — measured disagreement up to 0.045 normalized on pose 3, versus 0.005–0.02 for shoulders and knees. This is why hip-anchored vertical edges get their own tunables (§4.5) rather than inheriting the torso's.

### 4.5 Geometry

Shared intermediates, computed once:

```
shoulder_y = mean(left_shoulder.y, right_shoulder.y)
hip_y      = mean(left_hip.y,      right_hip.y)
torso_h    = hip_y - shoulder_y            # the scale reference for BOTH regions
```

`torso_h` is the only scale unit used. Everything is a fraction of it, so a derivation is invariant to subject size and framing. If `torso_h <= 0` the subject is inverted or the detection is nonsense: raise `DegenerateRegionError` (§5.3).

**Torso** — joints `left_shoulder`, `right_shoulder`, `left_hip`, `right_hip`:

```
x_span = max(xs) - min(xs)  over all four
x0 = min(xs) + x_inset * x_span          # INSET, both sides
x1 = max(xs) - x_inset * x_span
y0 = shoulder_y + top_drop * torso_h     # DROP below the shoulder line
y1 = hip_y      + bottom_extend * torso_h
```

**Hip / pelvis** — joints `left_hip`, `right_hip` for position; shoulders for scale only:

```
x_span = right_hip.x - left_hip.x  (abs)
x0 = min + x_inset * x_span        # x_inset defaults to 0.0
x1 = max - x_inset * x_span
y0 = hip_y - up_extend   * torso_h
y1 = hip_y + down_extend * torso_h
```

Then, for both: clamp all four edges to `[0, 1]`, convert to `(x, y, w, h)`, and reject degenerate results per §5.3.

**DEVIATION, stated loudly: the hip region does not use the knees.** The brief specified "hips+knees". Measured on `3_example.webp`, whose left knee is raised laterally above the hip line (`(0.788, 0.412)` vs hips at `y≈0.596`), the naive hips+knees bounding box is `(0.419, 0.405, 0.319, 0.397)` — a box 32% of frame width by 40% of frame height that sweeps across both thighs and the raised shin. That box **reproduces the exact bug this phase exists to fix.** Anchoring instead on the hip line and taking the *scale* from `torso_h` yields `(0.3685, 0.5653, 0.1487, 0.1517)` — compact, on the pelvis, clear of the raised leg. Using knees as a bbox corner is wrong whenever a knee is not below its hip, which is most interesting poses. As a bonus, dropping them removes two joints from the required set, and knees are exactly the joints that fail the visibility gate in practice (measured `right_knee` visibility: 0.64 on pose 1, **0.53** on pose 8).

### 4.6 Padding defaults, and why each number points the way it does

These are **starting points, not measured findings** — nothing has yet been rendered with them. They are parameters precisely so they can be tuned against real output; the defaults encode a direction of caution, and the direction is the part that matters.

**First, a definition that prevents the obvious misreading.** "Generous margin" here means *a large clearance between the box edge and the nearest limb* — it does **not** mean "a bigger box". For the horizontal axis these point in opposite directions: the pixels immediately outside the shoulder and hip landmarks are arms, so a generous margin is achieved by a **larger inset**, i.e. a *smaller* box. Every default below is set by asking "how far is this edge from the nearest thing that isn't torso", and margin is bought by shrinking, not growing. §5.8 is why the margins are set wider than a confident estimator would need.

| Parameter | Default | Direction and reason |
|---|---|---|
| torso `x_inset` | `0.15` | **Inward, and deliberately generous.** Shoulder and hip landmarks already sit at the body's outer silhouette; the pixels just outside them are *arms*. Expanding x is what put the mask edge across a raised arm. Shrink 15% of the box's own width per side — up from an initial 0.12 because §5.8 says horizontal joint error is worst exactly when an arm is near the torso, which is the same moment the edge placement matters most. |
| torso `top_drop` | `0.10` | **Downward.** The observed floating strap fragment was at the top edge, at the collarbone. Starting the box 10% of torso height below the shoulder line clears the collarbone/neck/strap band with room for shoulder-landmark error. |
| torso `bottom_extend` | `0.05` | Small outward. Below the hip line is lower belly, not limb, so a little expansion is cheap; kept small because MediaPipe's hip point is itself ±0.045 uncertain (§4.4). |
| hip `x_inset` | `0.0` | Neutral. Hip landmarks are femur-head centres and the pelvis is genuinely wider, which argues for expansion — but hands frequently rest at the hips, which argues for inset. With the two cancelling, take the raw hip span and let the operator tune. Note this is the least-confident dimension in the whole module: it depends on two landmarks (§4.4's worst-agreeing pair) and nothing else. |
| hip `up_extend` | `0.10` | Small overlap into the lower belly so torso and hip regions abut rather than leaving an unprocessed band between them. |
| hip `down_extend` | `0.40` | The largest number here and the most in need of tuning. 40% of torso height below the hip line covers the pelvis and upper thigh on a standing subject; reduced from an initial 0.45 because the lower the box extends, the closer its bottom edge gets to the knees — and knee-region estimates are the least reliable of all (§5.8). Reduce it first if thigh smearing appears. |

All are fractions of the subject (`x_span`, `torso_h`), never of the canvas — so the same defaults hold for a full-body and a three-quarter crop.

Worked results with these defaults, all four sampled poses, measured (these are the numbers the real-file test in §7.3 asserts against):

| pose | `torso_h` | torso bbox | hip bbox |
|---|---|---|---|
| 1 | 0.2955 | `(0.3668, 0.2589, 0.2174, 0.2807)` | `(0.4887, 0.4953, 0.1421, 0.1477)` |
| 3 | 0.3034 | `(0.2825, 0.3226, 0.1932, 0.2882)` | `(0.3685, 0.5653, 0.1487, 0.1517)` |
| 5 | 0.4175 | `(0.3795, 0.4259, 0.1655, 0.3966)` | `(0.3915, 0.7599, 0.1440, 0.2088)` |
| 8 | 0.3370 | `(0.5204, 0.3174, 0.1182, 0.3201)` | `(0.5312, 0.5870, 0.1327, 0.1685)` |

Pose 5's hip box reaches `y1 = 0.9687` and its torso box `y1 = 0.8225` — on a subject this large in frame the clamp is close, and is not theoretical.

When the staged flow (§6) is used, these are derived from the **rendered output**, not the reference photo, so the numbers above are illustrative of the geometry rather than the values any real job will use.

### 4.7 Provenance

`derive_*_region()` returns a plain `DetailRegionSpec`, which has no provenance field and gains none in this phase (changing a Phase-2 model to carry Phase-3 metadata is the wrong coupling). Instead, each function **logs one line at INFO** recording: the source image path, the region kind, each contributing joint's `(x, y, visibility)` rounded to 3dp, and the resulting bbox. When a render comes out wrong, that line is the difference between a five-minute diagnosis and a re-derivation from scratch. Match the existing logging format used elsewhere in the repo — per CLAUDE.md, logs are parsed downstream.

---

## 5. Failure modes and their contracts

Every one of these raises. None returns a degenerate box, a `None`, or a silently-clamped fallback. A wrong bbox is worse than no bbox: no bbox costs a re-run, a wrong bbox costs a pod-hour and a plausible-looking corrupted image that may not be noticed for days.

### 5.1 No pose detected — `PoseDetectionError`

`result.pose_landmarks` is empty. Overwhelmingly the likely cause is a skeleton render passed where a photo was expected (§2.2), so the message must name that first:

> `no pose detected in {path} -- MediaPipe requires a photographic image; a rendered OpenPose skeleton will always return zero poses (verified). If this is a skeleton render, pass its companion photo instead.`

### 5.2 Joint missing or below the visibility threshold — `JointNotVisibleError`

Every joint in the region's required set must be present with `visibility >= min_visibility`. Report **all** failing joints in one message with their actual scores, not just the first — a caller who has to iterate one occluded joint at a time will hate this module.

> `cannot derive hip region from {path}: joint(s) below min_visibility=0.50 -- right_hip (0.31). Pick a different pose reference or lower min_visibility explicitly, understanding that a low-confidence joint produces a confidently-wrong rectangle.`

Default `min_visibility = 0.5`. Chosen against real data: the borderline case in the pack is pose 8's `right_knee` at 0.527, and pose 1's at 0.64 — both genuinely uncertain. Since §4.5 removed knees from the required set, no pose in the current pack fails this gate, so 0.5 is not an active constraint today; it is the guard for pose #N that arrives later with a hip behind a chair. Do not raise it to 0.9 "to be safe" — that rejects valid three-quarter views.

### 5.3 Degenerate geometry — `DegenerateRegionError`

Raised when, after clamping:

- `torso_h <= 0` (hips at or above shoulders — inverted subject or garbage detection), **or**
- `w < min_extent` or `h < min_extent`, default `min_extent = 0.02` (2% of canvas).

The second guard exists because clamping to `[0, 1]` can turn an off-frame box into a 1-pixel sliver, and a sliver is an entire extra sampler pass that accomplishes nothing but still bills. The message must include the pre-clamp box, the post-clamp box, and the joint coordinates, so the cause is readable without re-running.

`DetailRegionSpec`'s own validator also rejects `w <= 0`/`h <= 0` and out-of-canvas boxes. That is a backstop, not the primary check: it fires *after* construction and its message talks about a bbox tuple with no idea a pose was involved. Fail earlier, with the pose in hand.

### 5.4 More than one person detected — `PoseDetectionError`

Configure `num_poses=1`. MediaPipe then returns the single highest-confidence detection. That is fine for a deliberate single-subject reference, but if a reference photo has a bystander there is no guarantee the intended subject wins, and a torso box on the wrong person is unrecoverable garbage. Set `num_poses=2` and raise if two are returned:

> `{path} contains {n} detected people; this module derives regions for a single subject only. Crop the reference to one person.`

The cost is one extra detection slot. The benefit is that a bystander becomes an error instead of a mystery.

### 5.5 Model asset missing — `PoseModelNotFoundError`

§3.4. Message carries the resolved path and the exact curl command. Never auto-download.

### 5.6 Unreadable or non-image file

Let Pillow's exception propagate, wrapped with the path via `raise PoseDetectionError(...) from e`. Do not catch broadly — per repo convention, never swallow.

### 5.7 The failure this module cannot detect, and must therefore document

**Aspect-ratio mismatch between the reference and the render canvas.** `agent/workflow_graph.py`'s module docstring already records the hazard: ComfyUI resizes the ControlNet hint to the latent's dimensions and **center-crops when the aspect ratio differs.** Normalized coordinates derived from a 768x1152 (2:3) photo are simply wrong on a 1024x1024 canvas — the subject has been cropped and rescaled, and the torso box will land somewhere else entirely.

This module never sees `spec.width`/`spec.height`, so it cannot check. Two things are therefore mandatory:

1. The module docstring and both `derive_*` docstrings state the rule in full: **the render's `width:height` must match the reference image's aspect ratio**, same as the Phase 1 rule for the skeleton itself.
2. Export a small guard the caller can invoke, and use it in §6's worked example:

```python
def assert_canvas_matches(image_path: Path, width: int, height: int, *, tol: float = 0.01) -> None
```

Raises `ValueError` naming both aspect ratios when `|photo_aspect - canvas_aspect| / canvas_aspect > tol`. It is the caller's job to call it; making it a one-liner is the most this layer can honestly do.

A related, quieter check worth building in: when the caller knows which skeleton will be fed to ControlNet, the photo and that skeleton must themselves share an aspect ratio for the transfer to hold. Measured, they do for the whole current pack (uniform scale at worst). If a future pose source breaks that, nothing else in the pipeline will notice.

*(In the staged flow of §6, this entire failure class evaporates: regions are derived from the rendered PNG itself, so the reference frame and the inpaint frame are the same pixels by construction. It remains live only for the single-pass usage in §6.5.)*

### 5.8 THE HONEST LIMITATION: MediaPipe is weakest exactly where we need it most

This deserves to be a numbered failure mode rather than a caveat, because it is the one risk that no error class in this module can raise on.

Pose estimators, MediaPipe included, are documented in the pose-estimation literature to degrade specifically under **overlapping limbs** and **extreme occlusion** — measurably lower keypoint accuracy when a limb crosses or abuts the torso. That is not a generic disclaimer; it is a precise description of the pose that produced the original artifact: a raised arm/leg near the torso, the very configuration where the mask edge must be placed most carefully.

So the failure mode is: **a raised limb overlapping the torso degrades the shoulder/hip estimate, the derived box is slightly wrong in the direction of the overlapping limb, and the result is the same smeared edge this phase was built to prevent — only now with the false confidence of having been "derived".** The module raises nothing, because a slightly-wrong landmark is still a high-visibility landmark. Note that `visibility` reports *occlusion confidence*, not *positional accuracy*; a 0.99 score on a limb-overlapped shoulder is entirely possible and must not be read as "this coordinate is accurate".

Three consequences, all of them already reflected in this design:

1. **Frame the benefit correctly.** MediaPipe does not solve boundary-crossing. It replaces a rectangle guessed once against one render — which is wrong for every *other* render — with a rectangle fitted to the actual subject, which is right most of the time and modestly wrong in the hard cases. That is a large risk reduction, not a guarantee, and this spec should not be quoted as claiming otherwise.
2. **Padding leans conservative** (§4.6). Because the estimates are least reliable precisely in the overlapping-limb case, margins are set wider than a confident estimator would need. Paying a slightly smaller mask in easy cases is the correct trade for surviving the hard ones.
3. **The staged human-review checkpoint (§6) is the actual safety net.** A person looks at the base render before any region is derived, and can look at the derived numbers before the second job is submitted. That checkpoint — not the detector — is what catches the residual cases. It is why §1.3 refuses to automate it away.

There is a cheap, non-mandatory heuristic worth considering if the failure recurs in practice: flag when a wrist or elbow landmark falls **inside** the derived torso box, and warn (do not raise) that an arm overlaps the region. It is advisory, it is two landmarks and a point-in-rect test, and it turns an invisible risk into a printed line. Build it only if the failure actually recurs.

---

## 6. Integration: the staged two-pass flow

### 6.1 The shape

Three steps, two ComfyUI job submissions, one human in between:

```
PASS 1   generate_from_json.py --config job_base.json
         controlnet set, detail_regions absent
         -> output/<job_id>.png   (pose-pinned base render, no inpainting)

  HUMAN  look at the PNG. Is the pose what was wanted? If not, reseed and repeat.
         Nothing downstream is worth doing until this render is good.

DERIVE   derive_regions.py --image output/<job_id>.png ...
         MediaPipe runs on the ACTUAL RENDERED PIXELS
         -> prints a "detail_regions": [...] fragment  (+ provenance to stderr)

  HUMAN  sanity-check the numbers. Paste into job_detail.json alongside
         "base_image": "output/<job_id>.png".

PASS 2   generate_from_json.py --config job_detail.json
         base_image set, detail_regions set, controlnet absent
         -> inpaint chain only, against the uploaded base PNG
```

Deriving from the rendered output rather than the reference photo is strictly more accurate: there is no inference about where ControlNet put the limbs, because the limbs are right there in the pixels. It also makes §5.7's aspect-ratio hazard structurally impossible for pass 2 — the image the regions were measured on *is* the image being inpainted.

It is also the standard ComfyUI production shape: a base pass, then a dedicated refine/inpaint pass with its own settings. Single-shot was a Phase 2 convenience, not a target state.

### 6.2 The seam: there is no "same graph" across two submissions — this is the part that needs new code

`apply_detail_regions()` sources region 0's pixels from whatever node `9`'s `images` input currently points at, captured before injection. In a single-pass job that resolves to `["44", 0]`, the FaceDetailer output — an image produced *inside the same graph*. Across two separate submissions there is no such node: pass 2's base image is a **file on disk from a previous job**. Nothing in the current code can express that, so the seam must be built. It is small.

**`apply_base_image(wf, image_name)` in `agent/workflow_graph.py`** — new, node `220`, following the `apply_controlnet()` pattern exactly (pure graph mutation, takes an already-resolved server-side filename, never does I/O):

```python
def apply_base_image(wf: dict[str, Any], image_name: str) -> str | None
```

- `image_name` empty/None → no-op returning `None` (byte-identical output — the regression-test branch).
- Otherwise: `reserve(wf, "220")`, inject `{"inputs": {"image": image_name}, "class_type": "LoadImage"}`, then `_patch(wf, "9", "images", ["220", 0])`. Returns `"220"`.
- **Ordering contract, and it is strict: must be called BEFORE `apply_detail_regions()`.** The latter reads node `9`'s `images` to find its pixel source; called in the wrong order it silently inpaints the base render instead of the uploaded file — the exact bug class Phase 2 §4.4 documents for CLIP resolution, in a new location. Document it in the docstring and pin it with a test.

**Why this prunes the base chain rather than wasting a render.** Verified against both templates: node `9` (`SaveImage`) is the **only** output node in `configs/flux_api_pod.json` and `configs/flux_api.json`. ComfyUI's executor is demand-driven from output nodes, so once node `9`'s `images` points at `220`, the entire base chain — `RandomNoise` 25, `BasicScheduler` 17, `BasicGuider` 22, `EmptySD3LatentImage` 27, both FaceDetailers 43/44 — becomes unreachable and never executes. Pass 2 costs only the region samplers. This is a measured property of these two templates, not a general ComfyUI guarantee: **if anyone ever adds a second `SaveImage`/`PreviewImage` to a template, the base chain stops being pruned and pass 2 silently doubles in cost.** Worth a comment in the template and a line in §10.

Node `30` (`ModelSamplingFlux`) and `10` (`VAELoader`) stay reachable via the region KSamplers, which is correct — they are needed. Node `6` gets pruned; `apply_detail_regions()` only reads its `clip` *input reference*, never its output, so this is harmless. Confirm it stays harmless (§10).

**`FluxBackend.generate()` in `agent/image.py`** — one new keyword-only parameter, mirroring the existing `controlnet=` handling:

```python
async def generate(
    self, spec, out_dir, loras=(), *,
    controlnet: ControlNetSpec | None = None,
    detail_regions: Sequence[DetailRegionSpec] = (),
    base_image: Path | None = None,
) -> Path
```

- When `base_image` is set: upload it via the existing `ComfyUIClient.upload_image()` (already proven by the Phase 1 skeleton path — it uploads an arbitrary local file), then call `apply_base_image()` **before** `apply_detail_regions()`.
- **`base_image` with empty `detail_regions` is a `ValueError`.** It would submit a job whose entire output is a verbatim copy of its input — a pod-billing no-op that looks like success. Reject it.
- `base_image` together with `controlnet` is legal but pointless (ControlNet conditions the base chain, which is pruned). Log a WARNING rather than raising — a harmless leftover key in a copied config should not be fatal.
- No new model. `base_image: Path | None` is a single path; wrapping it in a `BaseImageSpec` would be a class with one field.

**`generate_from_json.py`** — a `"base_image"` string key, resolved relative to the config file's parent exactly as `controlnet.image_path` already is (that precedent exists and must be followed, not reinvented), passed through to `generate()`. Record it in the sidecar so a pass-2 output records which pass-1 output it was built from — that provenance chain is the whole audit trail for a staged job.

### 6.3 `derive_regions.py`

Thin, argparse, no new abstractions:

```
python derive_regions.py \
  --image output/<job_id>.png \
  --torso-text "bare bronzed skin, natural skin texture, no clothing, soft studio light" \
  --torso-denoise 0.75 \
  --hip-text "..." --hip-denoise 0.75 \
  [--width W --height H] [--min-visibility 0.5] [--model PATH] [--json]
```

Behaviour: resolve the model; if `--width/--height` are given, `assert_canvas_matches()` (§5.7) **before** doing anything expensive — they are optional precisely because in the staged flow the image *is* the canvas and the check is vacuous; `detect_joints()` **once**; derive whichever regions were asked for; print a `"detail_regions": [...]` fragment ready to paste, plus the §4.7 provenance lines on stderr so `--json` stays pipeable. All tuning parameters (`--x-inset`, `--top-drop`, `--bottom-extend`, `--up-extend`, `--down-extend`) exposed as flags — that is what makes the tuning loop fast.

Emit the matching `"base_image"` line alongside the regions, so the paste is a single copy rather than two.

### 6.4 No derivation shorthand in the job config — and why

**Decision: no `"detail_regions_from_pose"` key.** Regions reach the job config as literal numbers, pasted by a human.

The argument, since the opposite is the tempting default:

1. **The padding defaults in §4.6 are unvalidated.** Nothing has been rendered with them. The next week of work is a tuning loop — derive, look, adjust `down_extend`, look again. A config shorthand makes every one of those iterations a full pod render. A script that prints numbers makes it instant, and the tuning happens where it is cheap.
2. **Inspectability is the entire point right now.** The failure being fixed was a bbox nobody could see was wrong until it had been rendered. Putting the derived numbers on screen, and into the job JSON as literals, means the job file still records exactly what was masked. A shorthand hides the numbers behind an inference run and makes the job file's meaning depend on a model bundle's version.
3. **Reproducibility.** Literal bboxes in the job JSON reproduce forever. A `"from_pose"` key reproduces only if the same `mediapipe` version, the same `.task` bundle, and the same reference file are all present — three new ways for an old job to stop reproducing identically.
4. **YAGNI.** The shorthand is maybe 20 lines and it can be added the day the defaults stop changing. Adding it now commits to a config surface before the thing it configures is understood.

A fifth argument applies specifically to the staged flow: a shorthand would have to name *which* image to derive from, and in pass 2 that image is the previous job's output — a filename that does not exist until pass 1 has run. Encoding "derive from the thing I rendered a minute ago" in a static config is a worse expression of the idea than pasting the numbers.

Revisit the config shorthand when: the padding defaults have survived a tuning round unchanged, **and** a second pose reference is in routine use. Both conditions, not either.

### 6.5 Single-pass usage is still supported, and still second-best

Nothing here removes the Phase 2 single-pass path: a job with `controlnet` + `detail_regions` and no `base_image` behaves exactly as it does today. Deriving regions from the *reference photo* ahead of time and rendering in one pass remains available, and is the right choice when burning two pod submissions on an exploratory seed sweep is not worth it.

It is second-best for two concrete reasons, and the docstrings should say so: the derivation is a prediction about where ControlNet will put the limbs rather than an observation (§5.8), and §5.7's aspect-ratio hazard is live because the measured frame and the rendered frame are different images. Use it for exploration; use the staged flow for anything being kept.

---

## 7. Test strategy — `tests/test_pose_regions.py`

### 7.1 The brief's synthetic-PNG test does not survive the mechanism change, and is replaced by something stronger

The original plan was synthetic PNGs with known-colour dots at known pixel positions, to verify centroid-finding. With colour matching gone (§2.3) there are no centroids to find, and MediaPipe returns **zero** poses on synthetic dot images — such a test would assert nothing.

The replacement is strictly better: because of the §4.2 layer split, all geometry is tested from **hand-written `dict[str, Joint]` literals**. No image, no model file, no `mediapipe` import, microsecond runtime, and exact expected values computed by hand. This is the bulk of the suite and it is where the real risk lives.

### 7.2 Pure geometry (no `mediapipe`, no files) — the majority of the tests

1. **Exact torso bbox** from a symmetric synthetic skeleton, e.g. shoulders at `(0.30, 0.20)` / `(0.70, 0.20)`, hips at `(0.35, 0.60)` / `(0.65, 0.60)`. Hand-compute with the §4.6 defaults: `torso_h = 0.40`, `x_span = 0.40`, `x0 = 0.30 + 0.15*0.40 = 0.36`, `x1 = 0.70 - 0.06 = 0.64`, `y0 = 0.20 + 0.10*0.40 = 0.24`, `y1 = 0.60 + 0.05*0.40 = 0.62`. Assert `bbox == pytest.approx((0.36, 0.24, 0.28, 0.38))`.
2. **Exact hip bbox** from the same skeleton: `x` spans the hips untouched (`x_inset = 0.0`), `y0 = 0.60 - 0.10*0.40 = 0.56`, `y1 = 0.60 + 0.40*0.40 = 0.76`. Assert `(0.35, 0.56, 0.30, 0.20)`.

   Pass the padding parameters **explicitly** in these two tests rather than relying on the defaults. The defaults are expected to change during §9's tuning rounds, and a test that silently encodes today's default will fail for the wrong reason tomorrow. Test the *arithmetic* here; test the defaults' existence separately and cheaply (a one-line assertion on the signature's default values, which is honest about being a tripwire rather than a correctness check).
3. **Left/right label invariance.** Swap the `left_*`/`right_*` keys' coordinates; assert the bbox is byte-identical. This pins the §4.4 claim so nobody "fixes" the mirroring.
4. **Scale/translation invariance.** Scale and translate the whole synthetic skeleton; assert the derived bbox scales and translates identically (within float tolerance). This is the property that justifies fractions-of-subject over fractions-of-canvas.
5. **Knees are irrelevant to the hip region.** Derive the hip bbox, then move both knees anywhere — above the hips, off-frame — and assert the bbox is unchanged. This pins §4.5's deviation so a later "fix" to re-add knees fails loudly.
6. **Padding monotonicity.** Larger `x_inset` yields a strictly narrower box; larger `down_extend` a strictly taller one. Cheap, and it catches a sign error, which is the single most likely bug in this module.
7. **Clamping.** A skeleton positioned so `y1 > 1.0` clamps to exactly `1.0` and still validates as a `DetailRegionSpec`.
8. **`torso_h <= 0`** (hips above shoulders) raises `DegenerateRegionError`.
9. **Sliver rejection.** A skeleton whose clamped box falls under `min_extent` raises `DegenerateRegionError` — not a `DetailRegionSpec` with `h = 0.001`.
10. **Missing / low-visibility joints** raise `JointNotVisibleError`, and the message names **every** failing joint (assert on the message content, per §5.2 — the multi-joint report is a contract, not a nicety).
11. **`derive_*_region(joints=...)` performs no I/O.** Pass a nonexistent `image_path` alongside an explicit `joints` dict; assert it returns a valid spec and does not raise. This pins the §4.3 precedence rule and proves the no-detection path.
12. **`**region_kwargs` passthrough.** `feather=32, grow_mask_by=4, cfg=3.0, steps=24` land verbatim on the returned spec.
13. **`assert_canvas_matches()`**: passes on 768x1152 vs a 2:3 image, raises on 1024x1024, and the message contains both aspect ratios.

### 7.2a `apply_base_image()` — additions to `tests/test_workflow_graph.py`

These live with the existing graph tests, not in `test_pose_regions.py`, because they test graph mutation and must follow that file's established patterns.

1. **No-op branch.** `apply_base_image(wf, "")` leaves `wf` byte-identical and returns `None` — the same regression shape the Phase 1 `cn is None` test uses.
2. **Injection.** Node `220` is a `LoadImage` with the given name, and node `9`'s `images` becomes `["220", 0]`.
3. **Collision.** A template already containing `220` raises `ValueError` via `reserve()`.
4. **The ordering contract, pinned.** Call `apply_base_image()` then `apply_detail_regions()`; assert region 0's `VAEEncode` (`254`) has `pixels == ["220", 0]`. Then a second test in the wrong order asserting region 0 reads `["44", 0]` instead — documenting the silent-wrong-source failure so a future refactor that reorders the calls fails a test instead of a render. Name it so the reason is obvious from the failure output.
5. **Chain integrity.** With `apply_base_image()` + 2 regions, node `9` ends up pointing at the *last* region's `VAEDecode`, not at `220`.
6. **`base_image` without regions raises.** Tested at the `FluxBackend.generate()` level in `tests/test_image.py`, where the validation lives.

### 7.3 One real-file test, guarded

Marked `@pytest.mark.slow` and skipped via `pytest.importorskip("mediapipe")` plus a `skipif` on the model asset's absence. It must never be the reason a clean CI run fails on a machine without the 9 MB bundle.

Input: `training/poses/some_good_poses/sgp-1.0/3_example.webp`. "Plausible" means these exact assertions — bounds, not fixture-brittle equality:

```
torso bbox (x, y, w, h):
    0.0 <= x, y  and  x + w <= 1.0  and  y + h <= 1.0
    0.10 <= w <= 0.60          # a torso is neither a sliver nor most of the frame
    0.15 <= h <= 0.60
    0.20 <= y <= 0.55          # below the head, above the knees
    w < h                      # an upright human torso is taller than it is wide
hip bbox:
    same in-bounds constraints
    0.05 <= w <= 0.50
    0.08 <= h <= 0.45
    hip.y > torso.y                        # pelvis below the chest
    hip.y < torso.y + torso.h              # and overlapping it, per up_extend > 0
    hip.x + hip.w > torso.x                # horizontally overlapping, not disjoint
    hip.x < torso.x + torso.w
detection:
    exactly 6 joints returned, all with visibility >= 0.9
```

Measured values (§4.6): torso `(0.2825, 0.3226, 0.1932, 0.2882)`, hip `(0.3685, 0.5653, 0.1487, 0.1517)`. Every bound above holds with margin, so a model-version bump that nudges landmarks by a few thousandths will not flake the test — while a mechanism regression (wrong axis, wrong sign, wrong joint) violates several at once.

Note this test uses the reference photo, not a rendered output, purely because a reference photo is a file that exists in the repo forever. It exercises the same code path the staged flow uses.

The `w < h` and the torso/hip relative-position assertions are the highest-value lines here: they encode *what a human body is*, which no coordinate-arithmetic bug can satisfy by accident.

### 7.4 Not tested, deliberately

- MediaPipe's own accuracy. Not our code.
- That `mediapipe==1.0.1` aborts. Asserting on a `SIGABRT` in-process is not something to build; the pin and §3.1 are the control.
- The model download. Network I/O in tests.
- Any actual render. This phase produces numbers; whether the numbers produce a good image is §9, a human judgment.

---

## 8. Related future work (explicitly NOT in this phase's scope)

1. **A final low-denoise full-image harmonization pass.** Standard ComfyUI production guidance for inpaint seams is: feather the mask *and* finish with a whole-image pass at low denoise (~0.15–0.25) to blend the edited regions back into a single coherent image. Phase 2 does the feathering; nothing does the harmonization. This is a **Phase 2 enhancement, orthogonal to pose derivation** — it would help hand-authored regions just as much — and it fits the staged flow naturally as an optional third pass. Flagged here so it is not lost; do not build it into this phase, and do not let it grow this spec.
2. **Automating the staged loop** once the padding defaults have stabilized: a single command that renders, derives, and submits pass 2. Deliberately withheld until the human checkpoint has proven unnecessary, which it has not (§5.8).
3. **An arm-overlap advisory warning** (§5.8), if the overlapping-limb failure recurs in practice.
4. **A colour-matching fallback** for pose sources that ship body-only `{n}_openpose.png` renders and no photo, if `mediapipe`'s weight ever becomes untenable. §2.3 has the confirmed palette and the `-full`-variant trap already written down, so this would be a short job — but it is not needed today.

---

## 9. Rollout and operations

**Deployment.** No flag, no migration, no pod change. The `base_image` seam is additive and inert when unset — an existing job config renders byte-identically. Reversible by deleting the new files and reverting three small diffs (`workflow_graph.py`, `image.py`, `generate_from_json.py`).

**Rollout sequence:**
1. Land the module + `apply_base_image()` + tests + dependency pins. Nothing observable changes; all existing jobs behave identically.
2. Prove the seam before trusting the geometry: run pass 1, then run pass 2 with a **hand-authored** bbox and `base_image` set. Confirm the output is the pass-1 image with one region modified, and confirm from the pod logs that the base chain did not re-execute (§6.2's pruning claim). Getting this wrong looks exactly like getting the geometry wrong, so establish it separately first.
3. Now run the real loop: pass 1 → `derive_regions.py` on the output → pass 2. Compare against the Phase 2 hand-authored render at the same seed.
4. If arm/leg smearing persists: raise `x_inset` in 0.04 steps. If a collarbone artifact persists: raise `top_drop`. If thigh smearing appears: lower `down_extend`. One parameter per render; record each in the sidecar.
5. When a setting survives two different poses unchanged, promote it to the default in code and note the render it was validated against.

**What to measure.** This is a local CPU authoring tool plus two pod submissions, so SLAs and alarms would be theatre. Three numbers are worth knowing: `detect_joints()` wall time (expect ~0.5–1.5s for the first call including graph construction — the model-load cost is why `joints=` exists); the visibility scores in the §4.7 log line (a reference whose joints sit at 0.6 will keep producing marginal boxes and should be retired rather than tuned around); and **pass-2 wall time, which should be a fraction of pass 1** — if it is comparable, the base chain is not being pruned and something is holding a reference to it (§6.2).

**The operational failures to expect**, in the order they are likely:

1. **Pass 2 silently inpainting the wrong base.** `apply_base_image()` called after `apply_detail_regions()` produces a valid image built on a freshly-generated base instead of the uploaded one. It looks like "the derivation is off"; it is an ordering bug. Check the region `VAEEncode`'s `pixels` input before touching any padding parameter.
2. **A plausible-looking box on the wrong aspect ratio** (§5.7) — only possible in the single-pass path (§6.5), and structurally impossible in the staged flow. Same tell: a region visibly off-body. Check `width:height` against the reference's aspect first.
3. **A subtly wrong box from an overlapping limb** (§5.8). No error, no log anomaly, just a smear in the same place as the original bug. The human checkpoint is the only control; if it recurs, widen `x_inset` before suspecting the detector is broken.

---

## 10. What to verify after implementation

1. `python -c "import agent.pose_regions"` succeeds in an environment with **no** `mediapipe` installed, and the pure-geometry tests pass there. If this fails, the §3.3 local-import rule was not followed and CI is now coupled to a 200 MB dependency.
2. `pip install -r requirements.txt` in a clean venv resolves `mediapipe` to a `0.10.x` wheel — **not** `1.x`. Then run the real-file test. A `SIGABRT` means the pin was widened or ignored.
3. `detect_joints()` called on `3_openpose.png` raises `PoseDetectionError` with the skeleton-specific message from §5.1 — not a generic "no pose found", and not an `IndexError` from indexing an empty landmark list.
4. Deriving torso and hip with a single shared `joints=` dict runs inference exactly **once** (time it, or count calls with a spy).
5. The `JointNotVisibleError` message lists all failing joints, not just the first.
6. `agent/pose_regions.py` imports nothing from `agent.comfy`, `agent.image`, or `agent.workflow_graph`. Grep it.
7. `git status` shows no 9 MB `.task` file staged.
8. Derived bboxes round-trip: paste the script's JSON into a job config, and `DetailRegionSpec.model_validate()` accepts every one without a validator complaint. If the module's `min_extent`/clamp logic is right, the Phase 2 validator should never be the thing that rejects a derived box.
9. Re-run the §0 cross-validation if the pose source ever changes. The whole design rests on MediaPipe-on-photo agreeing with the skeleton ControlNet consumes; that agreement was measured for this pack and is not a general guarantee.
10. **The base chain really is pruned.** Submit a pass-2 job and confirm from the ComfyUI execution log that nodes `25`, `17`, `22`, `27`, `43`, `44` never execute. If they do, node `9` is not the only output node in the template any more (§6.2) and pass 2 is quietly paying for a full render it discards.
11. **An existing single-pass job config still produces a byte-identical graph.** The `base_image=None` path must be a true no-op; this is the regression the Phase 1 and Phase 2 no-op tests both established a pattern for.
12. Pass-2 sidecars record the `base_image` they were built from. Without it, a staged output has no link back to its own base and the audit trail is broken at exactly the point someone will need it.
