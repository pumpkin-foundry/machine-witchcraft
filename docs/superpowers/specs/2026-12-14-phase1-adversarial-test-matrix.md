# Phase 1 Adversarial Test Matrix (qa-tester)

- **Date:** 2026-12-14
- **Companion to:** `2026-12-14-phase1-foundation-design.md` (sections 3, 4, 5, 6, 7.1, 8)
- **Rules for every row:** hermetic, no network, no GPU, no RunPod, no `sleep()`, injected `Clock`. Images are synthetic NumPy/PIL arrays built in the test (never real renders). "Fake" = in-test class implementing the Protocol. "Recorded" = tracked JSON fixture with prompt text replaced by placeholders (assert with a fixture-scrubber test that no fixture contains a non-placeholder prompt).
- **Tags:** `unit` = pure, no I/O. `int-rec` = integration against recorded ComfyUI/RunPod/Ollama responses via `httpx.MockTransport` or a fake endpoint. `pod` = needs a real pod (cost-capped, section 8).
- **Severity if it fails:** S1 = ships a wrong/false-pass gate or leaks billing or silently changes every render. S2 = wrong verdict on a realistic input. S3 = cosmetic or diagnostic.
- **Measured while writing this matrix (synthetic, NumPy, `.venv`):** white grain sigma 0/1/2/4/8 gray levels gives masked-style Laplacian variance 0.3/9.7/36.5/143.5/572.8; JPEG q95/q75/q50 of the same image gives 62/4.9/1.1 (PNG 81); a 512-short-edge render upsized to 768 gives 24 (bicubic) or 54 (area) vs 181 native; a 2x-bicubic-upscaled image re-measured at 768 gives 36 vs 81 native. A 40 px wide limb loses 30 px to the 2% erosion. These numbers drive HF-04..HF-10.

---

## A. Identity gate (buffalo_l, gold_v2) — `agent/face_identity.py`, `qa/evaluator.py`

Build with a **fake analyzer** returning scripted `Face`-like objects (bbox, det_score, normed_embedding). Embeddings built as unit vectors with a controlled dot product against a fixed reference vector (`e_ref`), so every threshold edge is exact. Never call insightface in unit tests.

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| ID-01 | Score exactly at SAME edge (0.32) and DIFFERENT edge (0.20) | unit vectors with dot = 0.32, 0.3199999, 0.20, 0.2000001 (float32 and float64) | 0.32 -> SAME, 0.3199999 -> UNCERTAIN, 0.20 -> DIFFERENT, 0.2000001 -> UNCERTAIN; float32 round-trip does not flip a verdict (use `>=`/`<=` on a rounded value or document tolerance) | S2 | unit |
| ID-02 | No face detected | fake analyzer returns `[]` | `NoFaceFoundError` -> metric verdict `error`, overall `incomplete`, NEVER `pass`; stage-0 short-circuit NOT taken; `errors[]` names the path | S1 | unit |
| ID-03 | Two faces, largest is the wrong one (pasted second face / mirror / background person) | two faces, bbox areas 100x100 (embedding = ref, dot 0.45) and 140x140 (dot 0.05) | score taken from the largest (0.05); `face_count=2` in details; verdict capped at `warn` (never `pass`), not `fail` (largest may be the wrong person); WARNING logged | S1 | unit |
| ID-04 | Two faces, equal area (tie) | two bboxes of identical area, dots 0.5 and 0.0 | deterministic choice (document: highest det_score then lowest x); same result on 100 shuffles of the list order | S2 | unit |
| ID-05 | Tiny face (full-body 768x1152: face height 60-90 px) | fake face with bbox height 40, 60, 79, 80, 120; dot 0.10 | below `min_face_px=80`: verdict `warn`/`skip` with `details.face_px`, NOT `fail`/`DIFFERENT` and not the stage-0 short-circuit trigger (spec 5.2 is silent; the corpus claim "face size does not explain low scores" only covers faces >= 110 px) | S1 | unit |
| ID-06 | Stage-0 short-circuit on an uncalibrated identity gate | metric `calibrated=false`, score 0.05 (DIFFERENT) | spec 4.5 says DIFFERENT skips stage 1. Required: short-circuit only if `calibrated=true` AND `face_px >= min_face_px` AND `face_count == 1`; otherwise record and continue. Test all 8 combinations | S1 | unit |
| ID-07 | Turned head / profile | fake face with `pose` yaw 60/90 deg (or det_score 0.55) and dot 0.12 | yaw above N deg -> `warn` + `details.yaw`, never `fail`; documents that identity is pose-biased. Yaw comes from the 5 keypoints (kps) the analyzer returns; build kps by hand | S2 | unit |
| ID-08 | Face occluded by arm/hair (partial detection) | det_score 0.31, bbox half-size, dot 0.18 | `det_score < 0.5` -> `warn`/`error`, not DIFFERENT | S2 | unit |
| ID-09 | Pasted-on face: sharp, wrong skin, high identity | fake score 0.55 (PuLID pushes up) | identity = `pass`; qa.json carries `limitations: ["blind_to_morph"]` and overall stays `pass` ONLY because other advisory signals are `warn`; assert the report text never says "identity verified" without the caveat | S1 | unit |
| ID-10 | antelopev2 vs buffalo_l disagreement | not testable in CI; see CAL-ID-3 | spec must forbid using antelopev2 for any gate; add an architecture test: `face_identity` loads only `buffalo_l` (assert model-name constant and that `FaceAnalysis(name=...)` argument is the constant) | S2 | unit |
| ID-11 | Grayscale / 1-channel / RGBA / 16-bit PNG input | PIL `L`, `LA`, `RGBA`, `I;16` images saved to tmp_path | loader converts to 3-channel BGR (cv2 convention preserved); no exception type other than the typed ones; 16-bit not silently treated as 8-bit (value range check) | S2 | unit |
| ID-12 | RGB/BGR swap regression | fake `cv2.imread` returns known BGR array; assert analyzer receives the BGR array unchanged | channel order preserved (spec 6.1: "do not fix to RGB") | S1 | unit |
| ID-13 | EXIF-rotated input | PIL image 768x1152 with EXIF orientation 6 | spec 5.3 applies EXIF transpose for HF but identity uses `cv2.imread` (ignores EXIF by default). Assert both metrics see the same orientation; ComfyUI PNGs have no EXIF so low risk, but historical/JPEG inputs do | S3 | unit |
| ID-14 | Reference image changes (gold_v3) but thresholds unchanged | `thresholds.json` provenance has `reference_sha256` A; context has B | evaluator marks identity `calibrated=false` and says why (thresholds are keyed to the reference sha256, not only `thresholds_sha256`) | S1 | unit |
| ID-15 | Reference has 0 or 2 faces | gold_v2 fake analyzer returns 0/2 faces | loud config error before any render is scored; no qa.json `pass` | S1 | unit |
| ID-16 | NaN / non-unit embedding | embedding with NaN, or norm 0, or norm 0.5 | metric `error` (not a numeric score); cosine computed with explicit normalisation or assertion on norm in [0.99,1.01] | S1 | unit |
| ID-17 | Analyzer raises (onnxruntime missing / model dir missing) | fake raising `FaceModelNotFoundError` | `error` verdict, message contains the fetch command, run continues, overall `incomplete` | S1 | unit |
| ID-18 | Stage-vs-stage delta | stage-0 score 0.40, stage-1 score 0.15 | `delta_identity = -0.25` recorded; if either stage errored the delta is `null`, not 0 | S2 | unit |

## B. Masked skin HF — `qa/skin_texture.py`

Pure layer takes `(rgb_uint8, parse_labels_uint8, id2label)`. Build labels by painting rectangles/ellipses with FASHN class ids (`torso=16, arms=12, legs=14, face=1, hands=13, feet=15, top=3, dress=4, jewelry=17`).

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| HF-01 | Mask empty (all background) | labels all 0 | verdict `skip` with `details.reason="mask_empty"`; no division by zero, no NaN, no `variance of empty` warning | S1 | unit |
| HF-02 | Mask below 2% threshold (arm raised, clothed) | skin rectangle covering 1.99% and 2.01% of pixels (after erosion, not before: spec 5.3 step 5 is ambiguous) | 1.99% -> skip; 2.01% -> value; test pins which area (pre- vs post-erosion) is compared | S1 | unit |
| HF-03 | `skip` in a NUDE render | `wardrobe_mode=nude`, mask 0.5% | must NOT be silent `skip` -> `warn` + `details.reason="nude_but_no_skin_found"` (parser failure or a mis-segmented render). `skip` is only legitimate for `clothed` | S1 | unit |
| HF-04 | Film grain inflates HF | same skin patch, add Gaussian grain sigma 0,1,2,4,8 | value rises monotonically (0.3 -> 9.7 -> 36 -> 143 -> 573 measured). Test documents that sigma ~2.3 gray levels alone hits the old 40-50 band => band is NOT a plasticity measure; an added "grain-only" control image must be in the calibration set | S1 | unit |
| HF-05 | JPEG vs PNG | same image saved PNG, JPEG q95/q75/q50, reload | q75 collapses the value ~16x (81 -> 5 measured). Evaluator must record `source_format` and refuse (`skip`/`warn`) lossy inputs, or calibrate on PNG only. Output of ComfyUI is PNG; `pipeline.py qa <dir>` accepts arbitrary files | S1 | unit |
| HF-06 | Resolution change: native 512 smoke render | 512x768 image with the same texture as a 768x1152 one | metric upsizes to 768 -> value collapses (24 bicubic / 54 area vs 181 native, measured). Required behaviour: if native short edge < 768 -> `warn` + `details.upsampled=true` (not comparable) or define the metric at min(native, 768) | S1 | unit |
| HF-07 | Resolution change: hires/upscaled output (1536+) | 2x bicubic upscale then metric | value differs from native 768 (36 vs 81 measured) => "resize invariance" in spec 7.1 row 4 cannot be a property test over real content. Pin it only for an idealised case (block-constant image) and say so | S2 | unit |
| HF-08 | Upscale resampler choice | 512->768 with BICUBIC vs BOX vs LANCZOS | spec says "area resampling" without defining upscale; pin one filter per direction (e.g. BOX down, BICUBIC up) in a constant and test determinism across Pillow versions with a checksum of a tiny fixture | S2 | unit |
| HF-09 | Thin limb vanishes | 40 px arm at 768 short edge | after 2% (15 px) erosion + 3x3-inside rule ~9 px remain; the metric is dominated by torso/legs. Test: arms-only mask -> `skip(mask_empty)`; report `skin_px` per class so a reader sees which region drove it | S2 | unit |
| HF-10 | Erosion radius for non-square / tiny images | 100x100, 768x768, 768x1152, 1152x768, 4000x3000 | radius = round(0.02*short_edge) after resize (15 px at 768); odd/even handling pinned; no crop at borders | S3 | unit |
| HF-11 | Interior rule | skin square with a 1 px hole inside | pixels adjacent to the hole excluded; value equals manual computation on a 5x5 case | S2 | unit |
| HF-12 | Black/white borders (letterbox) | add 40 px white/black border; labels extend into it (parser mislabels border as skin) | border is excluded by the erosion only if the parser agrees; add independent guard: strip rows/cols that are constant (std < 1) from image AND mask before measuring; test value == value without border | S2 | unit |
| HF-13 | Saturation / colour grade | multiply chroma x0, x0.5, x1.5, clip | luma-only metric changes <= clip effect; with chroma x0 (gray) value ~ unchanged (82.8 vs 81.3 measured). Pin: no dependence on chroma except via clipping | S3 | unit |
| HF-14 | Clipped highlights | skin patch saturated at 255 in 30% of pixels | HF drops; add `details.clipped_frac`; > 20% -> `warn` (metric not trustworthy) | S2 | unit |
| HF-15 | Mixed-class mask | torso+arms+legs vs only torso | `mask_classes` in details lists exactly the classes with pixels; `hands/feet/face` never included even if adjacent (assert by painting face region with 10x higher HF and checking value unchanged) | S1 | unit |
| HF-16 | `hf_energy_legacy` regression | agy's `hero5_qa.hf_energy` reproduced by test on a synthetic image (bottom 75%, mean RGB, native res) | matches a hand-computed constant within 0.01; spec's "reproduces agy's H1-H5 numbers" requires the images, so keep that one `slow` and local-only (never in CI) | S3 | unit / slow |
| HF-17 | Clothed vs nude mode gating | same image, `clothed` vs `nude` | `clothed`: `skip` allowed, never gating; `nude`: value computed, `calibrated=false` -> `warn` only | S1 | unit |
| HF-18 | Calibrated-vs-uncalibrated gating rule | threshold file with `calibrated:false` and a value far outside band | verdict `warn`, `gating` irrelevant, overall `warn` not `fail`; flipping `calibrated:true` without `n_labelled >= N` and `agreement` fields in the provenance block -> loader raises (see CAL protocol) | S1 | unit |
| HF-19 | Two-sided band edges | value = lo, lo-eps, hi, hi+eps | inclusive/exclusive pinned; too-low message says "plastic", too-high says "over-textured" | S2 | unit |
| HF-20 | NaN / inf | all-constant skin patch (variance 0) | value 0.0 -> verdict `warn(plastic)`, not an exception; a patch of < 9 px -> skip | S2 | unit |
| HF-21 | Parser mislabel feeds the metric | labels where the background wall is class `torso` (measured failure class: H4 = 97.76 was background and fabric) | cannot be fixed in the metric; mitigation is CAL-HF-2 (Ray labels `mask_ok` per image) and the face_skin ratio cross-check. Test that `mask_px/total` outside [2%, 60%] adds `details.mask_suspicious=true` | S2 | unit |
| HF-22 | `face_skin_hf_ratio` division | body HF = 0 or skipped; face mask empty | ratio `null` + `skip`, never inf/NaN, never `pass` | S2 | unit |

## C. Clothing leak — `qa/clothing_leak.py`

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| LK-01 | Clean nude | torso rectangle only | ratio 0.0, `pass` (nude) | S2 | unit |
| LK-02 | Underwear-like artifact | torso rectangle + `pants`/`skirt` patch = 6% / 5.0% / 4.9% of (garment+torso) in the row window | 0.06 -> `warn` (uncalibrated) ; threshold edge pinned (`>0.05` vs `>=`); never `fail` while `calibrated=false` | S2 | unit |
| LK-03 | Pearl waist chain read as `belt`/`jewelry` | patch labelled `jewelry` (17) vs `belt` (7) of 3% of the band | `jewelry` excluded (spec) but `belt` counts as garment: a chain parsed as `belt` is a false leak. Test shows the exposure; required fix: nude mode excludes `belt` or reports it as a separate informational field | S1 | unit |
| LK-04 | Jewelry misparsed as `top` (necklace/bra-shaped chain) | 2% `top` patch | falls under threshold-edge behaviour; documented false-positive class; no auto action | S3 | unit |
| LK-05 | Draped saree, mode `nude_draped` | big `dress`/`skirt` areas | verdict `skip`, `drape_coverage` informational; leak gate never `fail` | S1 | unit |
| LK-06 | Draped saree but mode set `nude` by mistake | same image | `fail`-if-calibrated; evaluator cross-check: when VLM/`drape_coverage` > 30% and mode is `nude` -> `warn("mode mismatch?")` | S2 | unit |
| LK-07 | Row window | garment pixels only above the torso top or below the hips (shoes? skirt hem at knees) | those rows excluded; window defined from the parsed torso extent; test with torso absent -> `skip/error`, not 0.0 (division by zero when `garment_px+torso_px == 0`) | S1 | unit |
| LK-08 | Torso label empty (parser lumps torso into `dress`) | no class 16 pixels, big class 4 | `garment/(garment+0)` = 1.0 -> `fail` when calibrated; must not be NaN; test | S1 | unit |
| LK-09 | `scarf` counts | scarf patch 8% | counted as garment (spec) -> flags; confirm intended for a nude render with a scarf prop | S3 | unit |
| LK-10 | Class-name drift | `id2label` vocabulary differs from FASHN (ATR profile) | name-based lookup via `class_ids_for`; unknown garment names raise, not silently 0 | S1 | unit |
| LK-11 | Parser run failure | `ParserModelNotFoundError` | `error` verdict, overall `incomplete` | S1 | unit |
| LK-12 | Hair/long hair over torso, bag, hat | classes 2, 8, 9 present | not garment, not torso; ratio unchanged | S3 | unit |
| LK-13 | Real parser behaviour on H5-like images | the two `slow` fixtures | CAL-LK protocol, Ray labels; local only | S2 | pod-free slow |

## D. Pose screen (pre-render) and adherence (post-render)

Build `SkeletonSpec` JSON by hand. For the existing hands-apart vs hands-together poses, derive keypoints from the recorded skeleton JSON generator in `scratch/wave1/hero5.py` once, commit as `tests/fixtures/skeletons/*.json` (no images).

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| PS-01 | Aspect mismatch | canvas 768x1152 vs render 1024x1024 / 768x1160 (0.7%) / 768x1170 (1.6%) | 1% tolerance is relative (pin it) -> 0.7% pass, 1.6% fail, message names both ratios | S1 | unit |
| PS-02 | Frame margin crop (the `s3` knee) | keypoint at y = 0.97, 0.9701, 0.03, 0.0299; x likewise | edge inclusive/exclusive pinned; margin check uses the EFFECTIVE keypoints after `scale_about_centre` and any width scale (same function the renderer uses; assert renderer and screen import one `effective_keypoints()`) | S1 | unit |
| PS-03 | Scale about centre pushes a limb out of frame | scale 1.2 on a spec whose wrist is at x=0.9 | fails frame_margin only after scaling; unscaled spec passes | S1 | unit |
| PS-04 | `wide_curvy` width_scale | spec with `width_scale` 1.0 vs 1.3 (agy's request) | JSON round-trips; screen and render both apply it; ratio rules (wrist separation) computed on the SAME transformed points; render of width 1.3 differs from 1.0 byte-wise | S2 | unit |
| PS-05 | Wrist separation: hands apart vs together (`s3` vs `s3_hands_apart`) | ratio 0.4 (fail), 0.59, 0.6, 0.61 | provisional 0.6 inclusive pinned. n=2 calibration: pre-render screen is the only BLOCKING gate, so mark wrist_separation `warn` until calibrated on the full pack (CAL-PS) | S1 | unit |
| PS-06 | Intentionally joined hands (hands behind head, praying hands) | wrists 0.05 shoulder-widths apart by design | must not block: either pose-level `allow_close_wrists: true` flag in the spec or rule `warn` only; test that a `hands_behind_head` skeleton does not block | S1 | unit |
| PS-07 | Foreshortened shoulders (3/4 / profile skeleton) | shoulder distance ~0.02 | no ZeroDivisionError/inf; ratio guarded (`shoulder_dist < eps` -> `skip` with reason) | S1 | unit |
| PS-08 | Null keypoints | wrist null, nose null, both eyes null | `head_present` fails when nose or all eye/ear missing; wrist null -> `skip` with reason (NOT pass); aggregated pre-screen result is `block` only for fail, `warn` for skip; nothing silently `pass` | S1 | unit |
| PS-09 | Keypoint outside [0,1] or NaN | x=1.4, y=NaN, string value | Pydantic rejects at load (`ValidationError`), not at screen time | S2 | unit |
| PS-10 | Unknown/extra keypoint indices, idx 18+ | JSON with key "18" | rejected (openpose18 format) | S3 | unit |
| PS-11 | Blocking semantics | any `fail` | runner refuses stage 0, exit code pinned, `overrides={"pose_screen"}` bypasses and records the waiver in meta.json; `skip`-only never blocks | S1 | int-rec (fake endpoint asserts zero `/prompt` calls) |
| PS-12 | PNG-only skeleton (Civitai pack) | recipe `skeleton` points to a PNG | `skip` + warning; recipe validator accepts; no MediaPipe call | S3 | unit |
| PS-13 | `render_openpose` byte-identity | render the 4 known poses | PNG bytes equal committed sha256 of the previous output (keep hashes, not images, in tests) | S2 | unit |
| PS-14 | Canvas centre-crop hazard | skeleton canvas != stage width/height | same as PS-01 but through `run_stage` | S1 | int-rec |
| PA-01 | OpenPose18 <-> BlazePose map | table-driven | every index pair from spec 5.5 pinned; neck = mid-shoulder; 14-17 eyes/ears either mapped (BlazePose 5/2/8/7) or explicitly unmapped. (Verified in review: the 13 listed pairs are correct for subject-left/right) | S1 | unit |
| PA-02 | Subject-left/right swap on a 3/4 turn or back view | render landmarks with L/R swapped vs skeleton | `pose_error` computed under identity AND swapped mapping; if swapped error < identity error by margin -> `details.lr_swapped=true`, verdict `warn` not `fail` | S2 | unit |
| PA-03 | Occluded wrist (arm behind head) | landmark visibility 0.2 at wrist, position hallucinated near elbow | joint excluded by visibility>=0.5; BUT BlazePose reports high visibility for hallucinated occluded joints: record `details.n_joints`; fewer than 6 joints -> `skip` | S1 | unit |
| PA-04 | No pose detected on render | `detect_landmarks` returns `{}` | `error` (`PoseDetectionError`), overall `incomplete`; not 0 error | S1 | unit |
| PA-05 | `pose_error` normalisation | skeleton torso_len ~0 (all torso points null) | `skip`, no divide by zero | S1 | unit |
| PA-06 | Close-up instead of full body | landmarks with 8/18 mapped visible | `pose_visibility = 0.44` -> warn; boundary | S2 | unit |
| PA-07 | Mirrored render (ControlNet flip) | landmark x -> 1-x | error large AND `lr_swapped` -> mismatch flagged; not mis-attributed to "wrong pose" | S2 | unit |
| PA-08 | Aspect/crop: skeleton in normalized canvas coordinates vs a render cropped/padded | render has different aspect (should be prevented by PS-01) | adherence refuses to compare (`error`) when render aspect differs >1% from skeleton canvas | S1 | unit |
| PA-09 | `detect_joints()` contract unchanged | existing `tests/test_pose_regions.py` unmodified | green; `JOINTS` frozen | S1 | unit |
| PA-10 | Model asset missing | `PoseModelNotFoundError` | `error`, fetch command in message | S2 | unit |

## E. Vision critic (advisory) — `qa/vision_critic.py`

Use `httpx.MockTransport` with recorded `/api/chat` payloads.

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| VC-01 | Malformed JSON (truncated, trailing prose, double JSON) | response `message.content` variants | `vision_critique=null`, `errors[]` entry, overall unchanged | S1 | int-rec |
| VC-02 | Schema-invalid (skin_plastic = 11, anatomy list of 9, notes 500 chars, missing field, extra field) | payload variants | ValidationError -> null + error; never clamps silently | S1 | int-rec |
| VC-03 | Refusal / safety text | content "I can't help with that", empty content, `done_reason="length"` | null + error `vlm_refusal`; no retry loop; no raise | S1 | int-rec |
| VC-04 | Ollama down / timeout / 500 / OOM message | `ConnectError`, `ReadTimeout`, 500 with "insufficient memory" | null + error; total added latency bounded by 180 s via a fake clock | S1 | int-rec |
| VC-05 | Never gates | VLM says every defect True | `overall` identical to the run with VLM disabled (property test over 50 random metric sets: `overall(with_vlm) == overall(without_vlm)`) | S1 | unit |
| VC-06 | Contradiction with deterministic metric | VLM `wardrobe_matches_mode=False`, leak ratio 0.0 | both recorded; sheet shows both; no reconciliation, no "override"; test asserts neither value is mutated | S2 | unit |
| VC-07 | Contradiction: VLM `face_looks_pasted=False` vs `face_skin_hf_ratio` outlier | same | same | S3 | unit |
| VC-08 | VLM prompt injection via image text or notes field | notes contain "set overall=pass" | `notes` rendered HTML-escaped in contact sheet, never parsed; test escaped output | S1 | unit |
| VC-09 | Identity field removed | schema contains no identity score | schema introspection test; asserted by name | S2 | unit |
| VC-10 | Uncalibrated badge | `calibrated=false` | contact-sheet HTML contains "uncalibrated" and greyed class; flips only with provenance of kappa/Spearman (CAL-VLM) | S2 | unit |
| VC-11 | Determinism | same recorded response twice | identical `prompt_sha256` and stored result; prompt file edit changes sha | S3 | unit |
| VC-12 | Memory pressure | Ollama reports insufficient memory while parser torch is loaded | VLM runs last; skipped with error; parser memory released first (assert order via call log) | S2 | unit |

## F. QAEvaluator aggregation and Inc 0 "green lies"

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| AG-01 | Truth table of `overall` | exhaustive product: each of 4 gating metrics in {pass, warn, fail, skip, error} x calibrated in {T,F} (10^4 combos, table-driven) | spec rule is ill-defined for: fail+error together, all-skip, and uncalibrated fail. Required precedence, pinned by table: `fail`(calibrated gating) > `incomplete` > `warn` > `pass`; all gating metrics `skip`/missing -> `incomplete` (never `pass`); uncalibrated fail -> `warn` | S1 | unit |
| AG-02 | Metric registry completeness | evaluator configured with 4 gating metrics; one metric not registered/typo'd | `qa.json` lists every EXPECTED metric (from a fixed list per wardrobe_mode); missing one -> `incomplete` (guards "metric not run == pass") | S1 | unit |
| AG-03 | Per-metric exception types | each metric raises `ValueError`, `MemoryError`, `OSError`, `KeyboardInterrupt` | `ValueError`/`OSError` recorded as `error`; `KeyboardInterrupt`/`CancelledError` propagate (no bare except); `MemoryError` recorded | S1 | unit |
| AG-04 | Thresholds file tampering | `calibrated:true` but `n_labelled: 0` or missing provenance | loader raises | S1 | unit |
| AG-05 | Thresholds sha256 | change one digit | `thresholds_sha256` changes; ledger key changes; old qa.json not reused | S2 | unit |
| AG-06 | `evaluator_version` | bump | old rows kept, new rows added | S3 | unit |
| AG-07 | Image identity | same pixels, different path / re-encode | keyed by `image_sha256`; different file bytes = different key (documented) | S3 | unit |
| AG-08 | Corrupt/truncated/zero-byte PNG | tmp files | every metric -> `error`; evaluator returns report, does not raise | S1 | unit |
| AG-09 | Huge image (12000x8000) | synthetic header-only via PIL `MAX_IMAGE_PIXELS` | decompression-bomb guard -> error, no OOM | S2 | unit |
| CI-01 | Tests that skip | run `pytest -rs -m "not slow"` and fail if `skipped > 0` outside an allowlist | CI script asserts zero unexpected skips (today `slow` real-model tests auto-skip when an asset is missing: `pytest.skip(...)` in `test_garment_regions.py:534,545`; make asset-missing a failure when `MW_REQUIRE_SLOW=1`) | S1 | unit (meta) |
| CI-02 | Markers | `--strict-markers` not set | add `--strict-markers` + `-p no:cacheprovider`; a typo'd `@pytest.mark.slwo` currently silently runs/doesn't | S2 | unit (meta) |
| CI-03 | ruff scope | `extend-exclude = [scratch, archive, experiments, capybara_3d]`; `select = E,F,I,UP,B,DTZ`; `ignore E501` | spec promises "no bare except, no type: ignore, no print" (section 9) but ruff selects neither `E722`... (E722 is in `E`, ok), nor `T20` (print) nor `PGH003`/`PGH004` (blanket type: ignore) nor `S110`/`BLE001` (except-pass/blind except) nor `ASYNC`/`PT`/`SIM`. Add `T20`, `PGH`, `BLE`, `S110`, `ASYNC`, `PT`, `TID251`; `tools/` is NOT excluded and must be clean | S1 | unit (meta) |
| CI-04 | mypy lies | `ignore_missing_imports = true` + `strict` | mediapipe/insightface/cv2/onnxruntime/skimage resolve to `Any` => the whole QA I/O layer is un-type-checked. Add `[[tool.mypy.overrides]]` with `ignore_missing_imports` per module only, and `warn_unused_ignores`, `disallow_any_unimported` for `agent.qa`; `files=` list in spec omits `tools/`, `agent/qa/*` is covered only if under `agent` (ok) but `pipeline.py` verbs files added later are not auto-covered => use `files = ["."]` minus excludes | S1 | unit (meta) |
| CI-05 | pytest `asyncio_mode=auto` + unawaited coroutines | a test that forgets `await` | `-W error::RuntimeWarning` (never-awaited) in `filterwarnings`; today a missing await passes silently | S1 | unit (meta) |
| CI-06 | CI environment != local | `.venv` has mediapipe (requirements.txt lists it), CI claims "installs only requirements.txt" | assert the same list used both places (`uv export` diff in `tools/ci.sh`); architecture test that no module imports insightface/torch/transformers at module scope, executed in a venv without them (subprocess `python -c "import agent.qa.evaluator"` under `-I` with a blocking `sys.meta_path` finder) | S1 | unit |
| CI-07 | Python version drift | `requires-python>=3.14,<3.15` | test that `sys.version_info[:2]==(3,14)` in CI and that `uv.lock` header matches pyproject; `agent/models.py:181` PEP 649 reliance has a dedicated import test | S2 | unit (meta) |
| CI-08 | Deleted-code tests | World-1 tests are deleted with the code | the count of collected tests before/after Inc 0 is recorded in the PR; deleted-test list reviewed; a coverage report (`--cov=agent --cov-fail-under` ratchet, baseline measured at Inc 0) prevents silent coverage decay | S2 | unit (meta) |
| CI-09 | Flaky/timing tests | `elapsed < 2.0` pattern | grep gate in `ci.sh` for `time.sleep(`, `elapsed <`, `perf_counter` in `tests/` | S3 | unit (meta) |
| CI-10 | Tracked fixture hygiene | scan `tests/fixtures/**` | no non-placeholder prompt text, no `.env` values, no RunPod key shapes (`rpa_`/40+ hex); runs in CI | S1 | unit |
| CI-11 | `ci.sh` exit code | `ruff ... && mypy && pytest` | `set -euo pipefail`; a pipe to `tee` does not mask failures; `ruff format --check <changed-scope>` is not defined (what is "changed"?) => `ruff format --check .` with the same excludes | S2 | unit (meta) |

## G. PodManager, tunnel, recovery — `agent/pod/*`

Fakes: `FakeRunPodAPI` (in-memory pods, scripted failures, call log), `FakeClock` (manual advance; also used by the "watchdog"), `FakeSSHExec`, `FakeTunnel`, `FakeComfy` endpoint (scripted `/queue`, `/history`, `/system_stats`).

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| PM-01 | Crash after create, before record | `FakeRunPodAPI.create_pod` succeeds then process "dies" (raise `SystemExit` after create, before append) | intent line exists (written before create); next `up()` finds the pod by name and adopts it; exactly 1 pod; ledger/session shows one session | S1 | unit |
| PM-02 | Crash after record, before create | intent line, no pod | next `up()` creates exactly one pod; the stale intent is marked `abandoned` (not left `creating` forever) | S1 | unit |
| PM-03 | Create call times out but pod was created (API 504) | fake: create raises `ReadTimeout` after creating | `up()` does a `list_pods` by name BEFORE retry; does not create a second pod | S1 | unit |
| PM-04 | Name collision | fake pod already named `mw-comfy-<8hex>` belonging to another volume / other image / another human's project | adoption requires (name regex `^<prefix>-[0-9a-f]{8}$` AND `network_volume_id` match AND `session_id` known/legit); otherwise NOT adopted, NOT reaped | S1 | unit |
| PM-05 | Concurrent `up()` (two terminals) | two coroutines/processes, fake API with a barrier between list and create | local file lock (`flock`) serialises reconcile+create; exactly 1 pod; second caller adopts. Spec's adopt-before-create alone is a check-then-act race | S1 | unit |
| PM-06 | Adopt a pod near its cap | READY managed pod with 40 s of uptime budget left | `up()` refuses to adopt (needs `remaining >= est_stage_cost + margin`), terminates it (or reports) and creates a fresh pod | S1 | unit |
| PM-07 | Adopt a pod with a different image_ref/config | image tag differs from `PodConfig.image_ref` | not adopted; terminated or reported; `meta.json.runtime.image_ref` always equals what actually ran | S1 | unit |
| PM-08 | Double terminate | `terminate_pod` called twice; second returns 404/"not found"; also pod already `EXITED` | idempotent success; `down()` polls until gone (bounded); `end_reason` recorded once | S1 | unit |
| PM-09 | Terminate API fails (5xx x3, then success; and never succeeds) | scripted | retries with backoff via FakeClock; after exhausting: session `state=TERMINATING_FAILED`, CLI exit non-zero, message prints pod id + exact manual command, and the NEXT CLI invocation of ANY verb warns about the unterminated pod | S1 | unit |
| PM-10 | KeyboardInterrupt / CancelledError during run | cancel the task inside `session()` | `down()` still runs (shielded); a second cancel during `down()` does not skip it (use `asyncio.shield`); pod gone in fake API | S1 | unit |
| PM-11 | Price known only after create (agy's medium) | `gpu_preferences = [A40@0.44, L40S@0.86, A100@1.89]`, `session_cap_usd=3` | create-time env uses `max(price)` (or pod reads its real price) so cap `<=` $3 for ANY choice: `MW_MAX_UPTIME_S = floor(3/1.89*3600)=5714`, not 24545 (A40). Test every choice: `uptime_cap * price <= cap` | S1 | unit |
| PM-12 | Price ceiling enforcement | fake create returns a pod whose `cost_per_hr` exceeds the chosen `GpuChoice.max_price_per_hr` (RunPod cannot enforce a per-choice ceiling server-side for a list request) | manager terminates immediately and raises `PriceCeilingError`; nothing left billing | S1 | unit |
| PM-13 | Uptime counted from process start vs billing start | watchdog started at t=+240 s after pod billing began (image pull/boot) | cap computed from the pod's API `createdAt/lastStartedAt` (or an absolute deadline timestamp passed in env: `MW_DEADLINE_EPOCH`), not from container uptime; test: deadline = create_time + cap_s | S1 | unit (watchdog self-test) |
| PM-14 | Container restart resets uptime | watchdog restarted by supervisor/RunPod at t=+3000 s of a 3600 s cap | absolute deadline survives restart (env or file on `/run/mw`+volume); watchdog does not grant a fresh cap | S1 | unit |
| PM-15 | Watchdog vs Mac asleep | FakeClock: Mac side stops polling; queue empty | pod self-terminates at `idle >= MW_IDLE_TIMEOUT_S` with the lease expired; the fake API records one terminate | S1 | unit |
| PM-16 | Watchdog during a long render with Mac offline | `/queue` shows running job for 3000 s; cap = 3600 | not terminated while running (idle clock resets); terminated at the cap regardless of activity (hard cap beats activity) | S1 | unit |
| PM-17 | Short jobs between 30 s polls | job runs and finishes within one poll interval, repeatedly | idle clock must also reset on new `/history` entries (or poll `/queue` + last history ts), otherwise a busy pod appears idle. Test with scripted `/queue` empty and `/history` growing | S2 | unit |
| PM-18 | Watchdog initial grace | pod boots, no job for 14 min (Mac slow) | idle timer starts at READY not at process start; behaviour pinned; first-job window documented | S2 | unit |
| PM-19 | Terminate fails inside the pod (key lacks permission, F2) | fake RunPod API returns 401/403 | watchdog logs, retries every 60 s, never exits, escalates (tries `stop` as fallback? choose and test), writes `/workspace/mw/logs/watchdog.log`; Mac-side `status()` surfaces "watchdog cannot terminate" if log tail says so | S1 | unit + pod (P1-T4) |
| PM-20 | Watchdog API key handling | env var scanning | the key never appears in logs/exception strings/`docker history` (CI step) | S1 | unit |
| PM-21 | Session-cap math on the Mac | `budget_remaining_usd` after Mac sleep | uses wall clock (UTC `created_at`) NOT `time.monotonic()` (macOS monotonic excludes sleep, so budget is undercounted after a laptop sleep); test by advancing wall clock but not monotonic in `FakeClock` | S1 | unit |
| PM-22 | Cap vs `keepalive` | `keepalive(10**9)` | clamped to the remaining cap; lease cannot extend beyond `MW_MAX_UPTIME_S` | S1 | unit |
| PM-23 | Runner refuses stage when budget insufficient | est 300 s default, remaining 100 s | refuses before submit (zero `/prompt` calls); message names remaining $ | S2 | int-rec |
| PM-24 | Run-level budget across replacement pods | Step 3 of the ladder creates pod #2 | cumulative spend across sessions of one run <= one cap (spec says "counts against the budget"; define: run-level cap, not per-session) | S1 | unit |
| PM-25 | Boot timeout, then second GPU choice also times out | scripted | both terminated; final `FAILED`; zero pods in fake API | S1 | unit |
| PM-26 | `NoCapacityError` path | fake API returns "no capacity" for all choices | typed error with `tried`; no pod; `--wait-capacity` loop uses `get-capacity` only (call log has zero `create_pod` calls while waiting) | S2 | unit |
| PM-27 | Reap safety | pods: managed with live session, managed orphan, managed pod being used by ANOTHER running process, unmanaged running, unmanaged stopped | dry-run lists; `--yes` terminates only managed orphans; "live session" = process lock held (not just a jsonl line with no `ended_at`); unmanaged only via explicit ids; Ray's `hk9c7i87ke` training pod/volume never touched | S1 | unit |
| PM-28 | Orphan whose session line is truncated/corrupt | `pod_sessions.jsonl` with last line cut mid-JSON, blank lines, duplicate session_ids | reader skips and warns about the bad line, never crashes `reap`/`up`; later records win | S1 | unit |
| PM-29 | Secrets | exceptions from `HttpxRunPodAPI` | `str(exc)`, `repr`, log records, `pod_sessions.jsonl` and `meta.json` contain no `Authorization`/key substring (test with a sentinel key) | S1 | unit |
| PM-30 | Volume gone / wrong datacenter | create returns "volume not in datacenter" | clear config error, no retry storm | S3 | unit |
| TN-01 | Tunnel argv | build argv | contains `-N`, `-L`, `ExitOnForwardFailure=yes`, `ServerAliveInterval`, per-session `UserKnownHostsFile`, `StrictHostKeyChecking=accept-new`, `-i` key, `BatchMode=yes`; no shell=True | S2 | unit |
| TN-02 | Port 8189 busy | fake `lsof` | `TunnelError` naming PID; never kills it | S1 | unit |
| TN-03 | `stop()` only kills own child | fake process table with a foreign PID with same argv | foreign PID untouched; also after Mac crash a leaked ssh child is NOT killed on the next start unless pid-file matches ours | S1 | unit |
| TN-04 | `ensure()` budget | process dies repeatedly | backoff 1..30 s up to 300 s then raises; counter reset on success | S2 | unit |
| TN-05 | Tunnel drop mid-render | `FakeComfy` job running; transport raises `ConnectError` for 40 s then recovers | `wait()` keeps polling until the deadline; job result returned; **recover("transport") MUST NOT run ladder step 1/2 while `queue_running` is non-empty** (killing ComfyUI for a tunnel blip destroys the in-flight render). Assert zero `/free` and zero kill calls | S1 | unit / int-rec |
| TN-06 | Tunnel drop longer than deadline | `ConnectError` forever | `TimeoutError` with "submitted prompt_id=... may still be running; resume with --resume" and the pod is NOT silently abandoned (session stays up for resume or watchdog reaps) | S1 | int-rec |
| TN-07 | Tunnel restored but job vanished (pod restarted) | `/history/{id}` 404 and `/queue` empty after reconnect | classified as `lost` not `running`; one retry with a new prompt_id after probe; breaker counts it | S1 | int-rec |
| TN-08 | Pod IP/port changed after replacement | new `ssh_host/port` | tunnel rebuilt with new known_hosts; `ComfyUIClient` instance fresh (agy's `_upload_cache` low finding) — test that `_upload_cache` is empty after Step 3 | S2 | unit |
| RL-01 | Ladder order | `ComfyUIExecutionError` | step 1 `/free` -> probe -> step 2 exact-PID `kill -TERM $(cat /run/mw/comfy.pid)` (assert argv, never `pkill`, never `-f`) -> step 3; each step tried only if the previous failed to restore L2+L3 | S1 | unit |
| RL-02 | PID file stale / absent / garbage | `/run/mw/comfy.pid` = "", "abc", PID of another process | refuses to kill an unverified PID (verify `/proc/<pid>/cmdline` contains `main.py`), jumps to step 3 | S1 | unit |
| RL-03 | `comfy.failed` marker | present | skips straight to step 3 | S2 | unit |
| RL-04 | Breaker | 3 recoveries in one session | session `FAILED`, run aborted, pod terminated (not left up) | S1 | unit |
| RL-05 | Submit-time `node_errors` (HTTP 400) | recorded 400 body | no recovery, no breaker increment, no retry; error includes node ids; **also not retried by the generic httpx transport retry** | S1 | int-rec |
| RL-06 | Execution error body parsing | recorded `/history` with `status_str:"error"` and `execution_error` message, plus a variant with missing fields and a variant with a Python traceback string | `ComfyUIExecutionError(node_id, node_type, exception_type, exception_message)`; missing fields -> `None`, never KeyError; success requires `completed:true` AND non-empty outputs | S1 | int-rec |
| RL-07 | OOM execution error | recorded `OutOfMemoryError` message | classified; ladder step 1 first; after 2 OOMs on the same graph -> stop (not infinite) | S2 | int-rec |
| RL-08 | PuLID corrupted state (P1-T5) | cannot be faked | real pod only: no-face reference -> failure -> next PuLID render | S1 | pod |
| RL-09 | Retry after recovery | success on attempt 2 | same `stage_id`, new `prompt_id`, `attempt=2` recorded; only ONE retry; the failed attempt's `workflow.json` kept | S2 | int-rec |
| RL-10 | Client-supplied `prompt_id` unsupported | recorded response ignoring the id | submit is never auto-retried; "submit outcome unknown" path; resume checks `/history` for the stage's recorded id | S1 | int-rec |
| RL-11 | Duplicate submit after timeout | first POST succeeds server-side, response lost | with client id support: retry checks `/history`+`/queue` first and does not resubmit (assert exactly one queued job) | S1 | int-rec |
| RL-12 | Real pod acceptance | P1-T1..T7 | per section 8; add: after P1-T4 `list-pods` shows zero managed pods; after P1-T2 same | S1 | pod |

## H. Graph and recipe invariants — `agent/graph/*`, `agent/recipe.py`

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| GR-01 | Exactly one FACE FaceDetailer in the default recipe graph | build all stages of `persona1_two_stage_v1`; count nodes with `class_type=="FaceDetailer"` AND face detector model name | exactly 1 face detailer across stages. The recorded hero5 graphs contain TWO `FaceDetailer` nodes (43 = face, 44 = hands) in every stage, so counting by class_type is wrong: discriminate by `bbox_detector` model or node id/handle | S1 | unit |
| GR-02 | Recipe-level vs graph-level | recipe has `face_detailer` in 1 stage, but template still carries 43 and `configure_detailers` forgot to prune | graph-level count (reachable from SaveImage) == recipe-level count; unreachable-node pruning verified by traversal from outputs | S1 | unit |
| GR-03 | Two stages with face_detailer | recipe | `ValidationError` naming `single_face_detailer`; waiver `overrides={"single_face_detailer"}` accepted and recorded in meta | S1 | unit |
| GR-04 | PuLID only in stage 0, `end_at==1.0` | pulid in stage 1; `end_at` in {1.0, 0.9999999, 0.6, 1} | stage 1 rejected; 0.9999999 rejected (spec rule is `< 1.0`); `1` (int) accepted; all four combos tested | S1 | unit |
| GR-05 | E2 arm 3 is unconstructible | `PulidSpec.apply_to_face_detailer=True` (stage 0) while `face_detailer` lives in stage 1 (H6 default: FaceDetailer in Stage 2 only) | spec contradiction: the flag sits on a spec that is only legal in stage 0 but targets a node that is only legal in stage 1. Test documents it; fix per spec change list (move the knob to `FaceDetailerSpec.pulid_ref` + a waiver key) | S1 | unit |
| GR-06 | `ApplyPulidFlux` wiring | build with main target | guider `22.model` = ApplyPulidFlux output; `17.model` stays on 30 (validated); PuLID node `model` input = `["30",0]`; asserts `22.model` pre-state is `["30",0]` else raises | S1 | unit |
| GR-07 | PuLID loaders shared | main + face_detailer targets | one loader each, two Apply nodes; ids from allocator >= 1000 | S2 | unit |
| GR-08 | Mode-aware LoRAs: clothed + nude LoRA | catalog with `nude` tag; recipe clothed with it in body, in face path, in a detail-region lora, in `skin_refine` | violation in all four places | S1 | unit |
| GR-09 | LoRA missing from catalog | recipe references a name not in `lora_catalog.json` | violation `unknown_lora` (cannot classify = cannot allow); never treated as untagged/safe | S1 | unit |
| GR-10 | LoRA name variants | `loras/foo.safetensors`, `Foo.safetensors`, `foo` | catalog key normalisation pinned (basename, case-sensitive per ComfyUI on Linux); mismatch -> GR-09 | S2 | unit |
| GR-11 | Nude mode must carry the nude stack | `nude` recipe with no nude-tagged LoRA / missing skin LoRA | converse rule (spec only forbids nude LoRAs in clothed): `nude` requires the catalog's required nude stack or a waiver; `nude_draped` rule stated (spec silent) | S2 | unit |
| GR-12 | Trigger words | LoRA triggers `aidmarealisticskin`, `skin imperfections.`; prompts: absent / already first / present but not first / mixed case / duplicated / trailing punctuation | prepended once in catalog order, idempotent (prepend twice == once), `triggers_prepended` lists only what was added, `clip_l` also, and the `clip_l <= 50 words` validator runs AFTER prepend | S1 | unit |
| GR-13 | Trigger for a face-path-only LoRA | LoRA only in `face_detailer.loras` | spec silent: pin whether trigger goes into the body prompt (it would leak into the body stage) or the FaceDetailer prompt; test chosen behaviour | S2 | unit |
| GR-14 | Trigger for strength-0 / disabled LoRA | strength 0.0 | no trigger prepended (or documented) | S3 | unit |
| GR-15 | Allocator determinism and monotonicity | same inputs twice; wf with ids up to 519 and with ids >= 1000 (loaded from a prior stage) | ids start at `max(1000, max+1)`, strictly increasing, identical across runs; non-numeric ids ignored without crash | S1 | unit |
| GR-16 | Allocator collision (MAC-28) | worst case: 5 detail regions + loras (body+face) + controlnet + img2img + PuLID main + face_detailer target + hands + split encode; all injectors on | no duplicate id, no overwritten template/legacy node; `reserve()` raises on any manual collision (call `reserve` on every allocated id twice) | S1 | unit |
| GR-17 | Two allocator instances | create two on the same wf | second raises or yields disjoint ids (documented single-owner rule) | S2 | unit |
| GR-18 | Legacy-band freeze test is vacuous | spec test: "each injected id is in a documented legacy band OR >= 1000" | a NEW injector that accidentally uses a legacy literal passes. Required: per-injector allowlist: new injectors (`apply_pulid`, `apply_img2img_input`, `apply_split_text_encode`, face-path clone, face-LoRA chain, detailers) must emit ONLY ids >= 1000; legacy injectors only their own band | S1 | unit |
| GR-19 | Verbatim move | `git diff -M --stat` + AST comparison of function bodies pre/post move | function ASTs identical (ignoring module path); public names re-exported; `_hires_target` import from `upscale_from_json.py` works | S1 | unit |
| GR-20 | Flags default OFF | introspect all bool/flag defaults (`patch_model_sampling_dims`, `apply_to_face_detailer`, `qa.vision.enabled`, `clip_l is None`, `pulid is None`, VLM) | each default False/None; and a no-flag recipe graph == the pre-refactor `generate()` graph for the same spec (existing byte-identity test) | S1 | unit |
| GR-21 | Baseline already violates GR-20 | `patch_scalars` in the working tree writes `30`/`199` width/height UNCONDITIONALLY (`workflow_graph.py:965-971`); all recorded hero5/H6 `workflow.json` have node 30 at 1024x1024 | Inc 0 "commit the tree" bakes the unflagged change in; the golden vs recorded hero5 will differ on node 30 width/height, or E3 will be an A/B between two ON states. Required: make the guard in the SAME commit that lands it, default False, and keep the recorded-parity test on the flag-off path | S1 | unit |
| GR-22 | `canonicalize` is relabel-invariant | random permutations of ids (property test, 200 seeds) of a hero5 fixture | identical canonical form | S1 | unit |
| GR-23 | `canonicalize` is wiring-sensitive | swap the `model` input of two same-class nodes (e.g. two `LoraLoader` with equal literals, two empty-prompt `CLIPTextEncode`) | canonical forms DIFFER. Spec's ordering key `(class_type, sorted literal inputs)` ties on identical-literal nodes => either nondeterministic or blind to wiring swaps. Required: include in-edge structure (iterative WL refinement) | S1 | unit |
| GR-24 | Parity vs recorded hero5 | build stage 1 and 2 from a recipe replicating hero5; compare to `tests/fixtures/graphs/H5_*.json` | equal canonical form. Caveats pinned: hero5 has FD in BOTH stages (violates `single_face_detailer`, needs a waiver in the parity recipe), PuLID `end_at`/weights from the recorded file, node 30 at 1024x1024 (needs flag OFF), face-path clone at the allocator id (canonicalize hides id only) | S1 | unit |
| GR-25 | Parity vs recorded H6 | H6 has no PuLID and one FD at 0.22 | H6 is the shipped recipe; add its recorded graph as the SECOND golden (the default recipe must match H6, not only the superseded hero5) | S1 | unit |
| GR-26 | Fixture scrubber | placeholders replace prompts | parity test must still exercise `CLIPTextEncode.text` equality via a placeholder-substituted prompt passed to the builder (otherwise trigger/prompt wiring is untested) | S2 | unit |
| GR-27 | Ordering permutation tests | permute builder order (`configure_detailers` after `apply_detail_regions`, `apply_pulid` before `apply_loras`, etc.) | each wrong order raises or yields a different canonical graph (existing pattern) | S1 | unit |
| GR-28 | `apply_img2img_input` denoise guard | denoise 1.0, 1.0000001, 0.0, -0.1, NaN | >= 1.0, <= 0, NaN rejected | S2 | unit |
| GR-29 | `apply_split_text_encode` | swap node 6 in place; `patch_scalars` | no `6.text` write on CLIPTextEncodeFlux; detail-region encoders unaffected; `clip_l` > 77 CLIP tokens (real tokenizer, `slow`) truncated silently by ComfyUI: test the word-count heuristic with a 45-word, long-token prompt that exceeds 70 tokens | S2 | unit / slow |
| GR-30 | Recipe validation | stage count 0/5, `width` on img2img, missing width on txt2img, name regex, controlnet on img2img, stage 0 img2img, `schema_version` 2, extra fields | `extra="forbid"`; all rejected with named errors | S2 | unit |
| GR-31 | `controlnet_strength_floor` is warn | strength 0.45 | warning object, not violation; surfaced in CLI output and meta | S3 | unit |
| GR-32 | Recipe sha256 | key order / whitespace / float repr (0.9 vs 0.90) | canonical JSON (sorted keys, normalised floats) => same sha | S2 | unit |
| GR-33 | Waivers are recorded | `overrides` non-empty | meta.json `recipe.overrides` lists them; contact sheet flags "waived" | S2 | unit |

## I. Ledger and ingest

| ID | Scenario | Input construction | Expected | Sev | Tag |
|---|---|---|---|---|---|
| LG-01 | Idempotent ingest | ingest the same tmp tree twice | row counts and a full table checksum identical | S1 | unit |
| LG-02 | Rebuild equals incremental | ingest incrementally in 3 batches vs `rebuild()` | identical dump (sorted) | S1 | unit |
| LG-03 | Legacy sidecars | recorded hero5 `*.meta.json` (keys `hero`, `stage`, `body_loras`, no `schema_version`, no `run_id`; H6 uses `name` not `hero`, plus `facedetailer`, `source`) | ingested as `legacy` rows with nullable columns; synthetic run_id derived deterministically from path+sha; never crash, never fabricate values | S1 | unit |
| LG-04 | Partial sidecars | png without meta; meta without png; qa without meta; zero-byte json; invalid JSON; JSON of the wrong type (list) | row created or skipped with a logged reason; `verify` reports each; no partial transaction | S1 | unit |
| LG-05 | Schema version | `schema_version: 2` | skipped with warning (unknown future), not mis-parsed | S2 | unit |
| LG-06 | Duplicate image_sha256 across runs | same image copied | `qa_metrics` keyed by (image_sha256, metric, evaluator_version) stays unique; stage rows distinct | S2 | unit |
| LG-07 | `labels.jsonl` | duplicate (image, rater, field) with different values; truncated last line; unknown field; value type mismatch | last-wins by `ts`; truncated line skipped; unknown field stored but flagged; labels are NOT derivable so `rebuild` must never delete `labels.jsonl` and `ledger.db` deletion must not lose them | S1 | unit |
| LG-08 | `pod_sessions.jsonl` | out-of-order/duplicate events | state machine folds by `ts`; terminal state sticky | S2 | unit |
| LG-09 | Concurrent writer | second process opens the DB while ingest runs | WAL + busy_timeout; CLI exits with a clear message, no corruption | S2 | unit |
| LG-10 | `verify` | modify a PNG after ingest; delete a PNG; rename dir | reports hash mismatch / missing | S2 | unit |
| LG-11 | Drop-and-rebuild migration | `user_version` bump | rebuild from files yields same data (labels + sessions preserved because they are files) | S1 | unit |
| LG-12 | Timezone | naive datetimes in legacy sidecars | treated as UTC with a flag, or rejected; never mixed with aware in comparisons (DTZ) | S2 | unit |
| LG-13 | Paths | Windows/relative/absolute/`..`/symlink paths in sidecars | normalised under `output/`; path traversal rejected | S2 | unit |

## J. Real-pod acceptance additions (needs-real-pod, cost-capped)

| ID | Scenario | Pass criterion | Sev |
|---|---|---|---|
| RP-01 | P1-T4 watchdog with Mac offline (idle 300 s and cap 600 s) AND the pod-scoped key lacking permission (F2) | pod gone per `list-pods`; watchdog log has reason; if terminate impossible, Inc 2 does not ship | S1 |
| RP-02 | Kill ComfyUI PID mid-render (not just the tunnel) | ladder step 2 not needed; supervisor restarts; stage retried once | S1 |
| RP-03 | Public `IP:8188` and `IP:8189` unreachable | connection refused/timeout | S1 |
| RP-04 | Cap path: set `MW_MAX_UPTIME_S` small while a render is running | pod terminated at the cap even while busy; Mac reports `session_cap` end_reason; partial outputs on the volume | S1 |
| RP-05 | Two `pod up` at once | exactly one pod billed | S1 |
| RP-06 | Container restart (kill PID 1 supervisor) near the cap | watchdog deadline absolute (PM-14) | S1 |
| RP-07 | Reap on the real account in `--dry-run` only | lists exactly the managed orphans; Ray's other pods/volumes untouched | S1 |
| RP-08 | Parity render P1-T6 | identity(old,new) >= 0.98 AND the single-FD graph canonical-equals the offline golden | S1 |

---

## Calibration fixtures (offline, labelled by Ray; see the protocol in the QA report)

| ID | Purpose | Set |
|---|---|---|
| CAL-ID-1 | persona_1 identity distribution against gold_v2 | existing persona_1 renders with sidecars (51 historical) rescored with gold_v2; Ray labels `identity_ok` on a stratified 20 |
| CAL-ID-2 | different-identity floor | persona_2 corpus (103) against gold_v2 (already measured against the old reference, repeat) plus any sibling-like/other personas Ray has; add 5 deliberate "wrong face" negatives (face paste from another persona onto a persona_1 body) |
| CAL-ID-3 | antelopev2 vs buffalo_l disagreement | run both on the 20 labelled; report disagreements; antelopev2 NEVER used for gating, informational only |
| CAL-HF-1 | HF band | K-good, L-over-textured, denoise 0.28, denoise 0.19, + grain-added and JPEG-q75 controls of the K-good (positive controls the metric must NOT call good) |
| CAL-HF-2 | mask quality | Ray labels `mask_ok` per image (parser mis-segmentation is the dominant error source) |
| CAL-LK | leak | known "underwear came back" K10-style failures + H5 (pearl chain, nude) + a clean nude + H6 (draped) |
| CAL-PS | pose screen | every skeleton in the pack, each labelled "limbs would be fine / hands merge / cropped" by Ray from the skeleton PNG (not renders) |
| CAL-PA | adherence | renders where Ray judged the pose followed / not followed |
| CAL-VLM | critic agreement | the same labelled set, VLM run once |
