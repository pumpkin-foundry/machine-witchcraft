# Spec: `verify_identity.py` — measured face-identity drift check

**Date:** 2026-09-17
**Status:** Proposed — awaiting backend-dev feasibility sign-off.
**Size:** Small. One module, one script, one requirements file, one fetch script, one test file. Read-only. If this grows a second mechanism, something has gone wrong.

**Amends:** nothing. **Does NOT amend:** the clothing-segmentation spec, the pose-derived-regions spec, or the `face_loras` mechanism in `agent/workflow_graph.py` / `agent/image.py` / `generate_from_json.py`.

---

## 0. The one-line problem

"Did persona_1's face drift?" has been answered by eye all session, and the eye has been wrong more than once. Replace the eye with a number.

Concretely: the `face_loras` mechanism now isolates the identity LoRA into FaceDetailer's own pass. The open question is whether that restores *the original identity* or merely produces a different-but-internally-consistent face. That question is a cosine similarity against a fixed reference, and nothing else.

**Canonical persona_1 reference:** `output/05f1cd7a-22d6-4cb6-962a-23d33feac394.png` — earliest persona_1 render (2026-09-15), seed `1234567` from `characters/persona_1.json`'s `seed_bank`, `lora_strength: 1.0`, per its sidecar `output/05f1cd7a-….json`.

---

## 1. Scope

### 1.1 In scope

- `agent/face_identity.py` — embedding + pure similarity/verdict layer.
- `verify_identity.py` at the repo root, next to `derive_regions.py` / `derive_and_render.py`.
- `requirements-face.txt` (§3.2) and `tools/fetch_face_model.sh` (§4).
- `tests/test_face_identity.py`.

### 1.2 Explicitly out of scope

- **Fixing drift.** This tool measures. It does not generate, re-render, tune a LoRA strength, or touch the generation path. Read-only.
- **`agent/garment_regions.py`, `agent/pose_regions.py`, the `face_loras` mechanism.** Zero edits, zero imports either direction.
- **Wiring into `generate_from_json.py` / the sidecar / any post-render auto-check.** A verification step that runs inside the render loop is a different (and much larger) design, with a failure mode — a job that fails because the checker did — that this tool must not acquire. Operator-invoked only.
- **`CharacterProfile.reference_image_path`.** The field exists (`agent/models.py:485`) and is `None` for persona_1. Populating it and letting `--reference` be inferred from `--character` is the obvious next step and is deliberately *not* in this spec: a reference that gets picked implicitly is the exact class of silent-wrong that `derive_regions.py --source` was made required to prevent. The operator passes the path.
- **Batch/corpus reporting, plots, DB persistence, face-crop dumps.** Print numbers to stdout; `--json` makes them pipeable. That is the whole reporting story.
- **Identity clustering, "which character is this?", face swapping, landmarks, age/gender.** `allowed_modules` is `['detection', 'recognition']` and nothing else.

---

## 2. Model/library decision — InsightFace `buffalo_l` (SCRFD-10G detector + ArcFace `w600k_r50`) via `onnxruntime`

**This section records measurements taken on this machine on 2026-09-17, not recollection.** Every rejected option was rejected against a fact.

### 2.1 Why a face-recognition embedding and not an image metric

Non-negotiable and already stated in the request, restated so it is not relitigated: pHash/SSIM/CLIP/DINOv2 measure "similar picture". Every render in this project deliberately varies pose, framing, lighting, and wardrobe while holding identity fixed — the exact axes those metrics respond to and the exact axis they cannot isolate. Only a model trained with an identity-discriminative objective (ArcFace's additive angular margin) separates "same face, different photo" from "different face, same photo".

### 2.2 Options evaluated (Python 3.14.4, arm64, macOS 26.3.1, no CUDA)

| Option | Verdict | Measured fact |
|---|---|---|
| **InsightFace 2.0 + onnxruntime 1.30** | **CHOSEN** | Installs from wheels only, in ~3 s, no compiler. `onnx` resolves to `onnx-1.22.0-cp312-abi3-macosx_12_0_universal2.whl` — **abi3, therefore cp314-compatible** (the cp314-specific macOS wheel is `cp314t`/free-threaded only, which would *not* have matched; the abi3 wheel is what saves this). `insightface-2.0-py3-none-any.whl` is pure Python — the historical "insightface needs a C toolchain for `mesh_core_cython`" pain point is gone in 2.0. |
| `facenet-pytorch` 2.6.0 | **Rejected — hard conflict** | Pins `numpy<2.0.0`, `torch<2.3.0`, `torchvision<0.18.0`, `Pillow<10.3.0`. This venv has numpy 2.5.0, torch 2.14.0, torchvision 0.29.0, and `requirements.txt` pins `numpy>=2,<3`. Not a warning; an unsatisfiable resolve. |
| `deepface` 0.0.101 | **Rejected** | Requires `tensorflow` + `keras` + `flask` + `pandas` + `gdown` + `mtcnn` + `retina-face`. A web framework as a transitive dependency of a similarity check is disqualifying on its own; TensorFlow on cp314/arm64 is a second, independent blocker. (DeepFace is still *cited* below — for its published threshold, §5.) |
| `face_recognition` 1.3.0 (dlib) | **Rejected** | `dlib` 20.0.1 ships **sdist only** — no wheel for any platform. Requires CMake + a full C++ build on this machine. Its embedding is a 128-d dlib ResNet from 2017, materially weaker than ArcFace R50 on exactly the hard case here (same person, large pose/lighting variation). Worse model, far worse install. |
| Hand-rolled ONNX (fetch `det_10g.onnx` + `w600k_r50.onnx`, skip the `insightface` package) | **Rejected — YAGNI inverted** | Avoids `onnx`/`scikit-image`/`scipy`, but requires reimplementing SCRFD anchor decoding + NMS + the ArcFace 5-point similarity-transform alignment: ~150 lines of numerically fiddly code whose bugs are silent (a subtly wrong alignment lowers every score uniformly and looks exactly like drift). Not worth it to drop four wheels. |
| MediaPipe FaceLandmarker (already installed) as the detector | **Rejected for this tool** | Would supply the 5 alignment points, but still needs an ArcFace backbone for the embedding — i.e. all the cost of the previous row, plus a second model. |

### 2.3 Measured behaviour of the chosen stack

Run on this machine, CPU execution provider, against this project's real `output/` corpus:

- Model load: **0.2 s**. Per-image detect + embed: **~0.09 s** at 1024×1024. 154 images in well under a minute.
- Disk: `buffalo_l.zip` is **275 MB**; only `det_10g.onnx` (16 MB) and `w600k_r50.onnx` (166 MB) are loaded under `allowed_modules=['detection','recognition']`.
- Embedding is 512-d; `Face.normed_embedding` is already L2-normalised, so cosine similarity is a plain dot product.
- Faces found in **153 of 154** persona_1/persona_2 renders (1 persona_1 and 3 persona_2 frames have no detectable face — real, expected, must be handled, §6).

**The calibration run (§5) is the load-bearing result and is why this spec recommends this model with confidence rather than by reputation.**

### 2.4 Named risks on this exact machine

1. **`scikit-image` deprecation is a live time bomb.** `insightface/utils/face_align.py:23` calls `tform.estimate(lmk, dst)`, which emits under skimage 0.26: `FutureWarning: 'estimate' is deprecated since version 0.26 and will be removed in version 2.2.` When skimage 2.2 lands, InsightFace 2.0's alignment — and therefore every score — breaks. **`requirements-face.txt` must pin `scikit-image<2.2` with this reason written in it.** Do not silence the warning; it is the only signal.
2. **Auto-download.** `FaceAnalysis.__init__` has **no `download=False` parameter** (verified signature: `(self, name='buffalo_l', root='~/.insightface', allowed_modules=None, *, addons=None, liveness_mode='normal', liveness_threshold=0.8, **kwargs)`). A missing model directory triggers a silent 275 MB fetch from GitHub. Same hazard class as `AUTODOWNLOAD HAZARD` in `agent/garment_regions.py`, and handled the same way: pre-check, then refuse (§4).
3. **`opencv-python` churn — checked, and it is clean.** `uv pip install --dry-run insightface onnxruntime` against the real `.venv` adds exactly 9 packages (`insightface`, `onnx`, `onnxruntime`, `scipy`, `scikit-image`, `imageio`, `tifffile`, `lazy-loader`, `ml-dtypes`) and **does not move `opencv-python`, `numpy`, `torch`, `mediapipe`, or anything else already installed**. The `mediapipe`/`opencv` stack that `agent/pose_regions.py` depends on is untouched. This was the single most likely way to break an unrelated module, and it does not happen — but re-run the dry-run before installing, because that is a property of today's resolve, not a guarantee.
4. **`liveness` addon.** InsightFace 2.0 has a liveness addon with `liveness_mode='normal'` defaulting on in the constructor signature. Its model is distributed separately and it is inert unless passed via `addons=`. Pass no `addons`; do not enable it.
5. **Model licence.** The InsightFace model zoo weights are published for **non-commercial research use**. Fine for this project's use; note it in the fetch script so it is not discovered later.
6. **Provider.** Use `providers=['CPUExecutionProvider']` **explicitly**. `CoreMLExecutionProvider` is not worth the nondeterminism risk for a 0.09 s workload, and letting onnxruntime pick means scores could change if a provider appears or disappears. A verification tool whose numbers move under it is worthless.

---

## 3. Module layout

### 3.1 Three layers, the same shape as `agent/garment_regions.py`

Deliberately identical so a reader of one can read the other:

```
load_analyzer() / embed_face()      I/O + onnxruntime + insightface.
                                    Untestable without the model asset.
        |  FaceEmbedding  (512-d float32 numpy vector + provenance)
        v
cosine_similarity() / classify()    pure numpy + float compare.
                                    Fully unit-testable, hand-built vectors.
        |  float / Verdict
        v
compare_to_reference()              thin composition. Returns Comparison list.
```

**IMPORT DISCIPLINE (non-negotiable, mirrors `agent/garment_regions.py`):** `insightface`, `onnxruntime`, and `cv2` are imported **locally, inside `load_analyzer()` / `embed_face()`**, never at module scope. `import agent.face_identity` and every pure function must work on a machine with none of them installed. `numpy` is already a pinned top-level dependency, so the pure layer and its tests stay green in CI with `requirements-face.txt` uninstalled. `tests/test_face_identity.py` asserts this explicitly.

### 3.2 Dependencies — a third file, `requirements-face.txt`. DECISION: do not extend `requirements-parser.txt`.

The request asks whether to extend `requirements-parser.txt`. **No.** The two sets are fully disjoint: face verification needs `insightface`/`onnxruntime`/`scipy`/`scikit-image` and **zero** torch; clothing segmentation needs `torch`/`torchvision`/`transformers` and zero onnx. Merging them forces a ~2.5 GB torch install on anyone who only wants to check a face, and forces onnxruntime on anyone who only wants garment regions. `requirements-parser.txt`'s own header documents it as the clothing-segmentation set; merging would make that comment false.

`requirements-face.txt`, in the established header style (LOCAL-MAC-ONLY, never the pod, never CI):

```
# Face-identity verification. LOCAL-MAC-ONLY -- never installed on the pod,
# never installed in CI. agent/face_identity.py's insightface/onnxruntime/cv2
# imports are local to load_analyzer()/embed_face(); the similarity and verdict
# layer needs only numpy and is fully tested without these. NOT merged into
# requirements-parser.txt: that file is the torch/transformers clothing-
# segmentation set and shares nothing with this one. See
# docs/superpowers/specs/2026-09-17-face-identity-verification.md section 3.2.
insightface>=2.0,<3
onnxruntime>=1.30,<2

# NOT cosmetic. insightface/utils/face_align.py calls skimage's
# SimilarityTransform.estimate(), deprecated in scikit-image 0.26 and REMOVED
# in 2.2. Unpinned, a future scikit-image silently breaks ArcFace's 5-point
# alignment -- which does not raise, it just lowers every similarity score and
# looks exactly like identity drift. See spec section 2.4 item 1.
scikit-image<2.2
```

Note this is `requirements-<feature>.txt` reaching n=2, which is the pattern generalising, not sprawl. Add a pointer line to `requirements.txt`'s trailing comment block alongside the existing `requirements-parser.txt` pointer.

---

## 4. Model asset — `tools/fetch_face_model.sh`

Shaped after `tools/fetch_parser_model.sh`: one-time, idempotent, never invoked by tests or by the module.

- Source: `https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip` — the canonical upstream release, not a third-party HF mirror. (`immich-app/buffalo_l` renames the files and `globalnebula/insightface-buffalo-l-onnx` has no provenance; neither is worth the supply-chain surface when the upstream tag is immutable.)
- **Pin by content:** verify `shasum -a 256` equals `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` (measured 2026-09-17, 275 MB) before unzipping, and **abort on mismatch**. This is the equivalent of `ParserProfile.revision` for a plain URL.
- Destination, resolution order matching `embed_face()`: `$MW_FACE_MODEL_DIR` if set, else `~/.cache/machine-witchcraft/face-model`.
- **Layout quirk, easy to get wrong:** `FaceAnalysis(name=N, root=R)` loads from **`R/models/N/`**, not `R/N/`. The zip's five `.onnx` files must land in `<root>/models/buffalo_l/`. Getting this wrong triggers the silent 275 MB auto-download instead of an error (§2.4 item 2). State it in the script's header comment.
- Idempotent: if `<root>/models/buffalo_l/w600k_r50.onnx` exists, print the path and exit 0.
- Header comment records the non-commercial-research licence (§2.4 item 5).

---

## 5. Threshold — derived from this project's own corpus, not asserted

A number pulled from a blog is not a threshold. This one was **measured on 2026-09-17** against the canonical reference vs. every render in `output/` with a `character_id` sidecar:

| Population | n | min | p10 | median | p90 | max |
|---|---|---|---|---|---|---|
| **persona_2** (different identity) | 103 | −0.036 | 0.012 | 0.070 | 0.153 | **0.170** |
| **persona_1** (same identity, all configs) | 51 | −0.122 | 0.138 | **0.379** | 0.453 | 0.518 |

Cross-check against the literature: DeepFace's published ArcFace cosine-*distance* threshold is 0.68, i.e. **cosine similarity 0.32**. That independent figure lands cleanly inside this corpus's same-identity mass and nearly 2× above its measured cross-identity ceiling.

**Therefore: two thresholds and an explicit uncertain band, not one threshold.**

| Verdict | Rule | Justification |
|---|---|---|
| `SAME` | `score >= 0.32` | DeepFace's published ArcFace cosine threshold; also ≈ this corpus's persona_1 median (0.379) region and 1.9× its cross-identity max. |
| `DIFFERENT` | `score <= 0.20` | Above the **measured** cross-identity max (0.170) across 103 samples, with headroom. Nothing that is genuinely a different person scored here. |
| `UNCERTAIN` | `0.20 < score < 0.32` | The honest answer. Eyeball *this* one. |

A single threshold would have to sit somewhere in that band and would silently manufacture confidence in exactly the cases the whole tool exists to flag. Both numbers are `--threshold-same` / `--threshold-different` overridable; `threshold_different >= threshold_same` is an argparse-time error.

**Two findings from the calibration that the coder must not "fix":**

1. **The low persona_1 tail is real drift, not bad detection.** Eleven persona_1 renders score below 0.25 — one at −0.122. Correlation between score and detected face height is **0.116** (none), and `det_score` on the low frames is normal (0.72–0.89, vs. the reference's 0.834). So these are not small faces or weak detections; the model is saying the face is genuinely different. **This is direct evidence that the tool would have caught what the eye missed, and it is the headline result of this spec.** Do not add heuristics that explain these away.
2. **Consequently, `--min-face-px` is a cheap sanity guard, not the explanation.** Smallest detected face in the corpus was 110 px tall; ArcFace's input is 112×112. Default `--min-face-px 80`, emit a warning (not an error) below it, and say in the docstring that face size did **not** explain the low scores here.

---

## 6. Behavioural contracts

### 6.1 `agent/face_identity.py`

```python
FaceAnalyzer = Any   # opaque insightface.app.FaceAnalysis handle; deliberately
                     # not typed, so this module never imports insightface at
                     # module scope. mypy strict is satisfied by the alias.

@dataclass(frozen=True)
class FaceEmbedding:
    vector: NDArray[np.float32]   # 512-d, L2-normalised
    bbox: tuple[float, float, float, float]   # (x0, y0, x1, y1) in PIXELS
    det_score: float
    face_count: int               # total faces detected in the frame
    image_path: Path

class Verdict(StrEnum):
    SAME = "SAME"
    UNCERTAIN = "UNCERTAIN"
    DIFFERENT = "DIFFERENT"

@dataclass(frozen=True)
class Comparison:
    candidate: FaceEmbedding
    score: float
    verdict: Verdict

class FaceIdentityError(Exception): ...
class FaceModelNotFoundError(FaceIdentityError): ...
class NoFaceFoundError(FaceIdentityError): ...

def load_analyzer(*, model_dir: Path | None = None, det_size: int = 640) -> FaceAnalyzer
def embed_face(image_path: Path, *, analyzer: FaceAnalyzer, min_face_px: int = 80) -> FaceEmbedding
def cosine_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float
def classify(score: float, *, threshold_same: float = 0.32, threshold_different: float = 0.20) -> Verdict
def compare_to_reference(reference: Path, candidates: Sequence[Path], *, analyzer: FaceAnalyzer | None = None, ...) -> list[Comparison]
```

- `load_analyzer()`: resolve `model_dir` → `$MW_FACE_MODEL_DIR` → `~/.cache/machine-witchcraft/face-model`. **Before constructing `FaceAnalysis`**, assert `<root>/models/buffalo_l/det_10g.onnx` and `…/w600k_r50.onnx` both exist; if not, raise `FaceModelNotFoundError` carrying the resolved path and the exact command `bash tools/fetch_face_model.sh`. **Do not add a download fallback.** Then `FaceAnalysis(name="buffalo_l", root=str(root), allowed_modules=["detection","recognition"], providers=["CPUExecutionProvider"])` and `.prepare(ctx_id=-1, det_size=(det_size, det_size))` — `prepare`'s `det_size` default is `None`, so passing it is mandatory. Missing `insightface`/`onnxruntime`/`cv2` → `FaceIdentityError` naming all three and pointing at `requirements-face.txt`, raised `from e`, never swallowed. Log one provider/root/det_size provenance line.
- `embed_face()`: read with `cv2.imread` (BGR — InsightFace's convention; **do not "fix" it to RGB**, that silently degrades every score). Zero faces → `NoFaceFoundError` naming the path (expected: 4 of 154 corpus images). Multiple faces → select the **largest by bbox area**, record `face_count`, and log a WARNING naming the count — never silently. Face height below `min_face_px` → WARNING, proceed. Returns `Face.normed_embedding` as-is (already unit-norm).
- `cosine_similarity()`: plain `float(np.dot(a, b))` after **re-normalising both** (defensive — a caller-supplied non-normalised vector must not produce an out-of-range score). Zero-norm input → `ValueError`, not `nan`. Clamp the result to `[-1.0, 1.0]` against float error.
- `classify()`: total, no exceptions; `>= threshold_same` → `SAME`, `<= threshold_different` → `DIFFERENT`, else `UNCERTAIN`. Boundaries inclusive on both ends as written.
- `compare_to_reference()`: builds one analyzer if not given and **reuses it for every image** (the `parsed=` precedent in `garment_regions`); embeds the reference once. A `NoFaceFoundError` on the *reference* aborts; on a *candidate* it is recorded and the run continues over the remaining candidates.

### 6.2 `verify_identity.py`

```
uv run python verify_identity.py \
  --reference output/05f1cd7a-22d6-4cb6-962a-23d33feac394.png \
  --candidate output/new_render.png [more.png ...] \
  [--threshold-same 0.32] [--threshold-different 0.20] \
  [--min-face-px 80] [--det-size 640] [--model-dir PATH] [--json]
```

| Flag | Required | Notes |
|---|---|---|
| `--reference` | yes | No default, ever (§1.2). |
| `--candidate` | yes | `nargs="+"` — satisfies "a reference plus a list of candidates" with zero extra code, and shell globbing (`output/*.png`) covers the corpus case. |
| `--threshold-same` / `--threshold-different` | no | §5 defaults. `different >= same` → `parser.error`. |
| `--min-face-px`, `--det-size`, `--model-dir` | no | §6.1 defaults. |
| `--json` | no | Emit a JSON array to stdout instead of the table. |

Behaviour: `logging.basicConfig(..., stream=sys.stderr, ...)` exactly as `derive_regions.py`, so provenance never pollutes stdout and `--json` stays pipeable. Existence-check `--reference` and every `--candidate` **before** loading the model. One line per candidate:

```
SAME       0.4381  faces=1 det=0.87 face_h=202  output/9d34d243-….png
UNCERTAIN  0.2153  faces=1 det=0.72 face_h=202  output/9217ec50-….png
DIFFERENT  0.0869  faces=1 det=0.89 face_h=198  output/179a81ca-….png
NO FACE        --                               output/00060f6f-….png
```

Then a summary line naming the thresholds in force, so a pasted result is self-documenting: `thresholds: SAME >= 0.32, DIFFERENT <= 0.20 (n=3: 1 SAME, 1 UNCERTAIN, 1 DIFFERENT, 1 no-face)`.

Exit codes: **0** = every candidate `SAME`; **1** = any candidate not `SAME` (`UNCERTAIN`, `DIFFERENT`, or no-face) — the printed verdict carries the distinction, the exit code is the scriptable gate; **2** = usage error, missing file, or `FaceModelNotFoundError`/`FaceIdentityError`. Deliberately not four exit codes: nothing consumes them yet, and a binary gate is what a `&&` chain wants.

---

## 7. Test strategy — `tests/test_face_identity.py`

Test the pure layer exhaustively; test the model layer once, guarded.

**Fast (no `insightface`, no `onnxruntime`, no `cv2`, no model file, no image — the non-negotiable property, same as `tests/test_garment_regions.py`):**

1. **Import discipline** — `import agent.face_identity` succeeds and every pure function is callable with none of the three installed; assert none of them is bound at module scope. (Mirror the existing `test_module_imports_without_torch_torchvision_transformers`.)
2. `cosine_similarity` — identical vector → `1.0`; negated → `-1.0`; orthogonal → `0.0`; a non-normalised input gives the same score as its normalised twin; zero-norm → `ValueError`; result is clamped to `[-1, 1]`.
3. `classify` — boundary table: `0.32` → `SAME`, `0.3199` → `UNCERTAIN`, `0.20` → `DIFFERENT`, `0.2001` → `UNCERTAIN`, plus `1.0` / `-1.0`. Parametrised. These boundaries are the product; pin them.
4. `classify` with custom thresholds, and `verify_identity.py`'s rejection of `--threshold-different >= --threshold-same`.
5. CLI wiring with `embed_face` monkeypatched to return fixed `FaceEmbedding`s: exit 0 when all `SAME`, exit 1 when any is not, exit 2 on a missing candidate file **with `load_analyzer` never called** (proves the ordering, which is the point of the pre-check), `--json` output parses and carries `score`/`verdict`/`path`.
6. A candidate raising `NoFaceFoundError` does not abort the remaining candidates; a reference raising it does.

**`slow`-marked (skipped cleanly when the model dir is absent, per the existing `slow` marker):**

7. Reference vs. **itself** → score ≥ 0.999, verdict `SAME`. Also the determinism guard: two calls on the same file give bit-identical vectors.
8. Reference vs. a known persona_2 render → `DIFFERENT`, score < 0.20. This is the one test that would catch a broken alignment (§2.4 item 1) — a skimage regression collapses this gap, and nothing else in the suite would notice.

**Not tested:** absolute scores of specific persona_1 renders. Those are the measurement the tool exists to produce; asserting them turns the corpus into a fixture and makes the suite fail when a LoRA changes — which is correct behaviour for the tool and wrong behaviour for a test.

---

## 8. Rollout

One new module, one new script, one new requirements file, one new fetch script, one new test file. Nothing existing is edited except a pointer comment in `requirements.txt`. No pod change, no CI change (`requirements-face.txt` is never installed there). Reversible by deleting five files.

**Acceptance — the check this spec is accountable for, in order:**

1. `bash tools/fetch_face_model.sh` succeeds and is idempotent on a second run.
2. Reference vs. itself scores ≥ 0.999.
3. Reference vs. any persona_2 render scores `DIFFERENT`.
4. **The real question:** reference vs. a fresh `face_loras`-enabled persona_1 render. `SAME` (≥ 0.32) means the fix restored the original identity. `UNCERTAIN`/`DIFFERENT` means it produced a different-but-consistent face — which is precisely the answer that could not be obtained by eye, and is a valid, useful outcome of this tool, not a failure of it.
5. Re-running step 4 on the same file twice gives the identical score.

---

## 9. What to watch for after implementation

- **`FaceAnalysis(root=R)` reads `R/models/buffalo_l/`.** If the fetch script's layout is off by one directory, InsightFace does not error — it downloads 275 MB silently and then works. If the first run is mysteriously slow, that is what happened; the pre-check in `load_analyzer()` is what prevents it, so verify the pre-check fires by pointing `--model-dir` at an empty directory and confirming `FaceModelNotFoundError`.
- **BGR, not RGB.** `cv2.imread` returns BGR and InsightFace expects BGR. A "helpful" `cv2.cvtColor` does not raise; it just lowers every score by a plausible-looking amount. If reference-vs-itself is 1.0 but every real comparison is suspiciously low, check this first.
- **Watch for the `scikit-image` `FutureWarning`.** It is currently emitted on every call and is the early-warning signal for §2.4 item 1. If it ever stops appearing *and* scores shift, the pin slipped.
- **Scores from different `--det-size` values are not comparable.** Detection box geometry feeds alignment. Record `det_size` in `--json` output and keep the default fixed when comparing across sessions.
- **A face detected at `face_count > 1`** means the largest box won. On a two-person frame that may be the wrong person, and the score will be low and look like drift. The WARNING is the only signal; do not let it be suppressed.
- **If `uv pip install -r requirements-face.txt` proposes moving `opencv-python`, `numpy`, or `mediapipe`, stop.** The measured resolve (§2.4 item 3) moves none of them, and `agent/pose_regions.py` depends on that stack. Re-run the dry-run and report rather than proceeding.
