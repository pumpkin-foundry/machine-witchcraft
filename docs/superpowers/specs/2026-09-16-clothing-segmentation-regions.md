# Spec: Clothing-Segmentation Detail Regions — Replacing Joint-Anchored Geometry with Garment Parsing

**Date:** 2026-09-16
**Author:** code-architect
**Status:** Implemented; **acceptance test §9/step 3 FAILED — read §14 first, then §13 for the disproved hypotheses and why they were excluded.** Current root cause (§14.3): the failure is **compositional** — a tile containing only the garment reads to the sampler as a macro shot rather than a medium shot, so it renders anatomy at the wrong scale. Revised rule (§14.5): **vertical extent from the garment union, horizontal extent from the body silhouette.** Excluded by measurement, do not revisit without new evidence: segmentation quality (§13.1), margin/padding *sizing* (§13.2), tile aspect (§13.3), garment ∪ torso on the horizontal axis (§14.1). **RESOLVED — read §21, then §18. §20 is retracted; do NOT delete anything.** The shipping design is the **silhouette rule** (§21.3 = §19.2 reinstated): y-band from the trimmed `{top, dress, torso}` union; x-extent from the trimmed body-half-restricted silhouette within that band; margins `0.0`; FASHN. Scoreboard on the fixed pipeline: **silhouette 2/2 poses clean, garment-only 1/2** (fails pose2 with the oversized-chest signature). Separately, §18 found and fixed a real **staged-flow canvas mismatch in `agent/image.py`** (`9462b9c`) that invalidated all pose3 render evidence; the `(0.17, 0.27, 0.46, 0.26)` acceptance target was hand-tuned *through* that bug and is retired. **NO DERIVATION RULE SHOULD SHIP — read §27.13 first.** Four seeds at one fixed configuration produced **four different defects and zero clean renders**. Which defect appears is **seed noise**; that one appears is **deterministic**. Every single-render attribution in §22–§27 is therefore void, including all A/B/C verdicts, the garment-noun hypothesis, and the clause-order hypothesis. The real finding is a **denoise squeeze** (§27.13b): 0.85–0.9 leaves the garment, 0.95 removes it but leaves anatomy unconstrained, and the two may not overlap — because the region sampler has **no negative prompt, no ControlNet, no per-region LoRA control**, and a prompt that does not cover the rectangle's contents. **Decisive next test (§27.13c): 3 seeds on a previously-clean configuration.** If it is not 3/3, crop-and-stitch §6.1's pre-registered escalation condition is met and region-derivation work **stops** in favour of a content-LoRA / inpaint-checkpoint spec. Surviving findings are listed in §27.13e — all arithmetic, pixel diffs, or advance predictions. Historical detail below:

**DENOISE (§25–§26) —** `denoise 0.9 → 0.95`, geometry unchanged, cleared garment removal on **two** poses (base_09 fully clean; base_03 chest clean). Every §22–§24 geometry comparison was therefore run **below the removal threshold** and measures little. `agent/models.py`'s documented `0.65–0.85` for garment removal is **below the working range** (§25.4 — confirm on ≥3 poses / ≥2 characters before editing it; it is LoRA-dependent). **Next render: `base_01 A@0.95`** (§25.3/§26.6) — the only job that can still change the design decision, since it tests whether "B > A" survives the correction. One residual defect isolated on base_03 (§26.3), matching crop-and-stitch §6.2's truncated-element prediction; `feather` has been `16` in every render against a documented `24–48` (§26.5). Meta-lesson in §25.5: **establish a working baseline before running comparisons** — three confounds (canvas, non-discriminating pose, denoise) all came from comparing variants in a regime where nothing worked. Historical detail below: Across two characters, the dominant failure is now **the garment not being removed at all** (4 of 6 renders in the last round), which no rectangle fixes: on base_09 a **18.3% wider box produced an identical result**. **Rule A is eliminated** (2 clean / 7 rendered). C remains best-supported (2/2, one character) but unsettled; B has one clean win and is simpler. **Next session is content triage, not geometry (§24.4)** — `denoise=0.95` and a garment-noun-free region prompt on base_09, the one pose proven geometry-insensitive. If neither clears, this is the **model prior**, and per crop-and-stitch §6.1 that is a different spec (content LoRA / inpaint checkpoint). Two structural blockers documented in §24.3: **no negative prompt** at `cfg=1.0`, and **no per-region LoRA control**. Historical detail below:

**ROOT CAUSE (§18) —** A **canvas-size mismatch in the staged flow**: `apply_detail_regions()` was handed `spec.width/height` (1024×1024) while the actual pixels were the base image (768×1152), so every pose3 region was cropped and pasted at the wrong coordinates. Not the compositor, not sampler variance. **All pose3 render evidence in §13–§17 is void** (§18.4), including §1's `(0.17, 0.27, 0.46, 0.26)` acceptance target, which was hand-tuned *through* the bug and is retired. pose2's render survives (its canvas matched). Fix in `agent/image.py` (§18.5); re-test plan in §18.6. **Surviving intact:** §15.1's class restriction (advance prediction), §13.2's context-ratio theorem, §16.4's trimming, §2's model selection, §5's hazards. `agent/workflow_graph.py` is correct as written — the bug is in its caller. Backend-dev feasibility sign-off received earlier (Linear **MAC-22**); its blocking condition — the missing `torchvision` dependency — is discharged (§4.1, §4.3 step 3, §8.4, §11, §11.2).

**Amends:** `docs/superpowers/specs/2026-09-16-flux-pose-derived-detail-regions.md` (Phase 3). This document **supersedes Phase 3 §4.5's geometry as the recommended path for garment regions** and **closes §6.3 of `2026-09-16-flux-crop-stitch-refinement.md`** (the deferred `derive_hip_region()` "garment mode"), under one mechanism rather than two.

**Does NOT amend:** `docs/superpowers/specs/2026-09-16-flux-crop-stitch-refinement.md`'s mechanism. **`agent/workflow_graph.py` is not modified by this document — not one line.** The crop-and-stitch subgraph, the `250-349` node range, and all six named hazards there are untouched and re-affirmed. See §6 for why, including why this change does **not** trip that spec's §3.3 revisit trigger for the community node pack.

**Does NOT delete:** `agent/pose_regions.py` or any of `tests/test_pose_regions.py`. Nothing in that module changes. See §3.3.

**Depends on:** Phase 1 (ControlNet, `200-219`) — merged. Phase 2 (`250-299`) — merged. Phase 3 (`220-229`, `agent/pose_regions.py`) — merged. Crop-and-stitch refinement (`250-349`) — merged and **live-verified** (geometry smoke test, feather-seam check).

---

## 1. The finding, stated once

Joint-anchored region geometry is a lossy proxy for garment extent, and no amount of offset tuning fixes it.

Measured, on a real seated leaning pose in a cropped bra top and skirt:

```
left_shoulder.x = 0.539   right_shoulder.x = 0.260
left_hip.x      = 0.567   right_hip.x      = 0.406
```

`derive_torso_region()` at its shipped defaults (`x_inset=0.15`, `top_drop=0.10`, `bottom_extend=0.05`) produced `bbox = (0.306, 0.339, 0.215, 0.287)`. Hand-widening to `(0.17, 0.27, 0.46, 0.26)` produced a clean, seamless result **through the same crop-and-stitch mechanism, unmodified**. The mechanism is correct; the rectangle was wrong.

Read the two boxes side by side and the shape of the error is unmistakable:

| edge | joint-derived | known-good | error |
|---|---|---|---|
| x0 | 0.306 | 0.17 | **0.136 too far right** |
| x1 | 0.521 | 0.63 | **0.109 too far left** |
| width | 0.215 | 0.46 | **53% too narrow** |
| y0 | 0.339 | 0.27 | 0.069 too low (cuts the strap band) |
| y1 | 0.626 | 0.53 | 0.096 too low (reaches for the hip line; the hem is at the navel) |

The raw shoulder-to-hip x-span is `0.567 − 0.260 = 0.307`. The garment is `0.46` wide — **1.5× the joint span** — and extends beyond the outermost joint on *both* sides. `x_inset` moves the edges **inward**; for a garment they must move **outward**, by an amount that depends on the garment, not on the skeleton. `x_inset = -0.25` would fix this pose and break the next one.

This generalizes, and the generalization is the whole point:

- **Bust width exceeds the shoulder–hip x-span.** Always. There is no skeletal landmark at a garment's lateral extent.
- **Strap height sits above the shoulder line.** `top_drop` is signed the wrong way for a strapped garment.
- **A crop top's hem ends at the navel; a full dress's ends at the knee; a draping skirt's ends wherever it drapes.** All three have the same hip joints.

The thing being estimated — the garment silhouette — is **not a function of the skeleton**. The fix is to estimate it from the thing that actually carries the information: the pixels.

**This also explains the still-open failure (3)** from the crop-and-stitch spec §2.4 (the hip region producing literally zero change on a draping skirt). That was filed as a separate coverage bug awaiting a `derive_hip_region()` "garment mode". It is not a separate bug. It is this bug, on the lower body. One fix closes both, which is why §3.4 unifies them instead of shipping two tuned offset sets.

---

## 2. Model selection

### 2.1 Both candidates, verified against the live Hugging Face API (not recalled)

Fetched 2026-09-16 from `huggingface.co/api/models/...` and each repo's raw `config.json` / `preprocessor_config.json`. Everything in this table is quoted from those files.

| | `mattmdjaga/segformer_b2_clothes` | `fashn-ai/fashn-human-parser` |
|---|---|---|
| Architecture | `SegformerForSemanticSegmentation`, backbone `nvidia/mit-b2` | `SegformerForSemanticSegmentation`, backbone `nvidia/mit-b4` |
| Params / weights | ~27M, `model.safetensors` 109,493,236 B | 64,008,402 (F32), `model.safetensors`, ~256 MB repo |
| Training data | ATR (`mattmdjaga/human_parsing_dataset`) | fashion / virtual-try-on corpus (undisclosed) |
| Classes | 18 | 18 |
| Inference input size | `"size": 512` (square) | `{"height": 576, "width": 384}` (2:3 portrait) |
| Processor | `SegformerImageProcessor` | `SegformerImageProcessor` |
| License | `other` → NVIDIA SegFormer license | `other`, `license_name: nvidia-segformer`, same link |
| Downloads / likes | 213,485 / 508 | 64,644 / 32 |
| Last modified | 2025-09-19 | 2026-01-10 |
| Published IoU | Mean IoU 0.69; Upper-clothes 0.78, Skirt 0.65, Pants 0.84, **Dress 0.55**, Belt 0.30 | none published |

Label vocabularies, verbatim from each `config.json`:

```
ATR  (mattmdjaga): 0 Background 1 Hat 2 Hair 3 Sunglasses 4 Upper-clothes 5 Skirt
                   6 Pants 7 Dress 8 Belt 9 Left-shoe 10 Right-shoe 11 Face
                   12 Left-leg 13 Right-leg 14 Left-arm 15 Right-arm 16 Bag 17 Scarf

FASHN:             0 background 1 face 2 hair 3 top 4 dress 5 skirt 6 pants
                   7 belt 8 bag 9 hat 10 scarf 11 glasses 12 arms 13 hands
                   14 legs 15 feet 16 torso 17 jewelry
```

### 2.2 The stability argument for `segformer_b2_clothes` does not survive inspection

The stated lean toward `segformer_b2_clothes` was "boring/stable — matches the bar we held `mediapipe` to". That bar is about *runtime surface*, and on runtime surface **the two models are indistinguishable**:

- Same `class_type` (`SegformerForSemanticSegmentation`), same auto-classes, same `SegformerImageProcessor`, same `from_pretrained` call, same `local_files_only` / `revision` kwargs (verified present in the installed `transformers 5.17.0` — see §11), same NVIDIA SegFormer license, same weight format.
- Neither requires a custom inference server, a custom node, or a non-`transformers` runtime.
- Swapping between them is a **label map and an input size**, and this design (§4.2) puts both in a frozen `ParserProfile` constant. The swap is one identifier in one module-level constant, and CI proves both profiles are internally consistent.

So "stable" is not a discriminator. What *is* a discriminator is whether the label vocabulary can express the thing we need.

### 2.3 Decision: **`fashn-ai/fashn-human-parser` is the default. `mattmdjaga/segformer_b2_clothes` is the pinned, first-class alternate.**

Three reasons, in descending weight:

1. **ATR has no bare-skin torso class, and this pipeline's primary use case is garment removal.** The observed bug is a **cropped bra top with an exposed midriff**. Under ATR, exposed midriff belongs to no class — it falls to `Background` or bleeds into `Upper-clothes`, and which one it does is exactly the uncertainty at the bottom edge we are trying to eliminate. FASHN has `torso` (16), a bare-skin class, which means the upper/lower seam is *labelled* rather than inferred. It also separates `hands` (13) from `arms` (12), which directly answers the uncertainty `derive_hip_region()`'s docstring calls out by name ("hands frequently rest at the hips") — the reason its `x_inset` default is a shrug at `0.0`.

   This becomes decisive in the **staged two-pass flow**, which is the flow this feature exists to serve. Pass 2 re-derives regions from the *rendered PNG*, which may be partially undressed. Under FASHN that render parses cleanly (`torso` where the garment was, remaining `top` where it survived), giving a *shrinking* garment mask that converges. Under ATR the same render is a vocabulary hole.

2. **FASHN's inference input size is 384×576 — exactly this project's canvas aspect.** The renders are 768×1152 = 2:3. FASHN's fixed input is 2:3. `segformer_b2_clothes` squashes every input to 512×512, which on a 768×1152 render is a **1.5× vertical compression of the subject at inference time** — precisely the axis where the observed bug's vertical edges were wrong. Logit upsampling (§5, `LOGIT-UPSAMPLE HAZARD`) restores the output resolution but not the information lost to anisotropic preprocessing. This is not a tiebreaker; it is a per-axis accuracy argument on the axis that failed.

3. **B4 over B2**, 64M params over 27M, and a fine-tune purpose-built for garment boundaries rather than a general human-parsing benchmark. Weight size (256 MB vs 110 MB) is irrelevant — this runs locally, once per pose, on a 48 GB machine.

**Honest cost of this call, stated plainly:** FASHN is newer (first published 2026-01-09), has 3.3× fewer downloads and 16× fewer likes, and **publishes no IoU numbers at all**. `segformer_b2_clothes` publishes per-class IoU and has three years of community use behind it. If FASHN underperforms on the first three real poses, **flip `_DEFAULT_PROFILE` to `ATR_PROFILE` and ship** — that is the entire migration, and §9's rollout step 3 is the explicit decision point where that happens.

**Why the profile abstraction is not premature generalization:** there are two concrete, named, implemented-on-day-one profiles with genuinely incompatible integer vocabularies (`5` is `Skirt` in both by coincidence; `7` is `Dress` in one and `belt` in the other — see the `LABEL-VOCAB HAZARD`). Two real implementations of one interface is the threshold at which an interface is justified. It is not a plugin system; it is a frozen dataclass with five fields.

### 2.4 Also evaluated, and rejected

- **`fashn-human-parser` (the pip package).** FASHN's own README recommends it: *"The package uses `cv2.INTER_AREA` for resizing (matching training), while the HuggingFace pipeline uses PIL LANCZOS."* That accuracy gap is real and matters here. But adopting the package adds a single-vendor, four-month-old PyPI dependency that wraps `opencv` to do one resize. **We take the accuracy and refuse the dependency:** §4.3 owns the resize ourselves with `PIL.Image.Resampling.BOX` (an exact box-average, the same operation `INTER_AREA` performs on downscale) and passes `do_resize=False` to the processor. Three lines, no new dependency, and directly unit-testable — the same trade the crop-and-stitch spec §3.2 made against `ComfyUI-Inpaint-CropAndStitch`.
- **SAM / SAM2 + text prompting (Grounded-SAM).** Produces superb boundaries, but needs a *prompt* to know what to segment, which reintroduces the guessing this spec exists to delete, plus a >2 GB model and a second detector. A closed-vocabulary parser that names `top` and `skirt` is the right abstraction level.
- **CLIPSeg.** Explicitly declared dead in Phase 2 §2.1. Nothing here revives it; it is open-vocabulary with soft, low-resolution masks, which is strictly worse than a closed-vocabulary parser for this task.
- **A ComfyUI segmentation custom node.** Rejected — see §6.2, where the argument is stronger than the crop-and-stitch one.
- **Tuning `x_inset` / `top_drop` / `bottom_extend` harder.** Rejected in §1 on the arithmetic.

---

## 3. Design decisions

### 3.1 Segmentation **replaces** joint geometry. It does not supplement it.

Every edge of a garment region comes from the garment mask. No joint sets any edge, scales any extent, or gates any derivation.

The supplementary roles that sound plausible were each evaluated and each dropped:

- **"Joints disambiguate left/right."** They do not, and cannot help: both `derive_torso_region()` and `derive_hip_region()` are already provably left/right-label invariant (`test_hip_bbox_is_left_right_label_invariant`, `test_torso_...`), because both take `min`/`max` over an unordered set. There is no left/right ambiguity to resolve.
- **"Joints disambiguate front/back."** Neither region's geometry consumes facing, and neither will. This is a solution to a problem no consumer has.
- **"Joints exclude the arms."** This was `x_inset`'s entire job. Segmentation gives an *actual arm mask* (`arms`, `hands`). If arm exclusion is ever needed it is a mask subtraction in the same vocabulary, not a joint heuristic. It is not needed in Phase 1 (§7), because the garment mask already excludes the arms by construction — an arm in front of the torso is labelled `arms`, not `top`.
- **"Joints sanity-check the segmentation."** The most defensible of the four, and still rejected: it would couple `garment_regions` to `pose_regions`, make MediaPipe a hard prerequisite of a path that otherwise does not need it, and double the per-derivation model load. The failure it guards against — segmenting a garment on a background figure or a poster — is caught more cheaply and with zero coupling by the percentile-trimmed bbox (§4.4) and the `min_coverage` gate, *and* by the operator who is already looking at the printed numbers before pasting them into a job config (Phase 3 §5.8: the human-review checkpoint is the actual safety net).

**Consequence, and it is load-bearing: `agent/garment_regions.py` imports nothing from `agent/pose_regions.py`.** Two sibling modules, one shared output type (`DetailRegionSpec`), zero coupling, no cycle possible.

### 3.2 One private core, three named public wrappers

`agent/pose_regions.py` made the "two named `derive_*_region()` functions, not one generic `derive_region_from_joints()`" call, and that call was right **there** — the torso and hip derivations have genuinely different arithmetic (torso uses four joints and an inward inset; hip drops the knees entirely, uses a hip-only x-span, and takes its scale from `torso_h`). Different math, different functions.

**Here the math is identical.** Upper and lower garments differ only in *which label ids form the mask* and in *how much margin the fuzziest edge needs*. Duplicating identical percentile/margin/clamp arithmetic across two functions would create two places for the same bug.

So: one module-private `_derive_garment_region(...)` holding all of it, and three thin public wrappers that pin a class-name set and carry argued per-region margin defaults:

```
derive_upper_garment_region()   classes: {top, dress}
derive_lower_garment_region()   classes: {skirt, pants, dress}
derive_full_garment_region()    classes: {top, dress, skirt, pants}
```

The third exists because a one-piece dress genuinely *is* one region, and the first two would each return a full-length box on a dress-wearing subject — a silent, plausible-looking, completely wrong result. That case is detected and refused, not guessed (`DRESS-AMBIGUITY HAZARD`, §5).

**`belt` is in none of the default sets**, deliberately: ATR measures it at **IoU 0.30**, the worst class in the model, and it straddles the upper/lower seam, so a false positive distorts whichever box includes it. It is reachable via the explicit `classes=` override on the private core's public escape hatch, and that is the correct amount of access for a class we do not trust. `scarf` is excluded for the same-shaped reason: an accessory that can sit far from the garment and balloon the bbox.

**Naming:** `upper` / `lower`, not `torso` / `hip`. The old names are anatomical, and the finding of this spec is that these regions are not anatomical. Keeping `torso` would import the exact mental model that produced the bug.

### 3.3 `agent/pose_regions.py` stays, untouched, and is not deprecated by deletion

Zero lines change in `agent/pose_regions.py` and zero lines change in `tests/test_pose_regions.py`. Reasons:

1. It is correct for what it claims. Its geometry is right; its *inputs* are a bad proxy for garments. The "resample the pelvis at low denoise" use case (as opposed to "remove a draping skirt") is still served correctly by `derive_hip_region()`.
2. It is the **no-extra-model fallback**. MediaPipe and its 9 MB `.task` asset are already installed. The parser needs `torch` + `transformers` + a 256 MB download. A path that works without those is worth keeping.
3. Deleting it is a large, irreversible diff with no benefit; keeping it costs one docstring paragraph.

**One documentation change** is required there and it is not optional: add a `GARMENT REGIONS: USE agent/garment_regions.py` block to the module docstring of `agent/pose_regions.py`, and a one-line pointer in each of `derive_torso_region()`'s and `derive_hip_region()`'s docstrings, stating that for **garment extent** these functions are known-wrong (with the §1 table's numbers) and naming the replacement. Without that, the next person tunes `x_inset` again.

### 3.4 Upper and lower are fixed by one mechanism, together

The crop-and-stitch spec §6.3 deferred the hip/skirt case and argued for separation on attribution grounds ("ship both at once and a good render tells you nothing about which change earned it"). That argument was correct **when the two fixes were different mechanisms** (a node-graph change vs. a defaults change). It does not apply now: both regions are fixed by the *same* function with the *same* arithmetic, and shipping only the upper half would leave `derive_hip_region()` as an actively misleading attractive nuisance.

Attribution is preserved a different way: rollout (§9) derives and renders the **upper** case first, alone, against the known-good box from §1 as a numeric control, and only then the lower case. Sequenced verification, single mechanism.

---

## 4. The mechanism

### 4.1 Three layers, the same split `pose_regions.py` uses

This is deliberately the same shape, so a reader of one module can read the other:

```
parse_human()          I/O + torch/transformers.  Untestable without the model asset.
       |  ParseResult (numpy uint8 (H, W) label array + id2label dict)
       v
class_mask()           pure numpy.   Fully unit-testable, hand-authored arrays.
mask_to_bbox()         pure numpy.   All clamping, trimming, margin, rejection.
       |  tuple[float, float, float, float]
       v
derive_*_garment_region()   thin composition.  Returns DetailRegionSpec.
```

The seam between layer 1 and layer 2 is a **plain `numpy` array plus a plain dict**. Every geometry rule, every margin default, every clamp, every degenerate rejection lives in layer 2 and is tested by hand-building an 8×10 `uint8` array with a rectangle of class ids in it — no model file, no `torch` import, no image. `numpy` is already a pinned dependency (`numpy>=2,<3`), so **CI stays green with none of `torch`, `torchvision`, or `transformers` installed**. This is the non-negotiable property; §9.1 tests it explicitly.

**`IMPORT DISCIPLINE`, to be written into the module docstring verbatim in shape from `pose_regions.py`'s, with one addition that module did not need:**

> `torch`, `torchvision`, and `transformers` are imported LOCALLY, inside `parse_human()`, never at module scope. This module — and its geometry half — must be fully importable and testable on a machine with none of them installed. Do not hoist the imports.
>
> **`torchvision` is a hard runtime requirement, not an optional accelerator, and it is not a transitive dependency of `transformers`.** Under the pinned `transformers 5.x`, `SegformerImageProcessor` is torchvision-**backed**: `transformers/models/segformer/image_processing_segformer.py` line 25 is a module-scope `import torchvision.transforms.v2.functional as tvF`, and the class is built on `TorchvisionBackend`. Because `transformers` resolves its public names lazily, `from transformers import SegformerImageProcessor` **succeeds** without `torchvision` present and only fails at `.from_pretrained()` **call** time. The consequence: a missing `torchvision` surfaces as a confusing `ImportError` in the middle of the first real derivation, not at install time and not at import time. `parse_human()`'s dependency-check must therefore name **all three** packages and point at `requirements-parser.txt` — do not let this be discovered by a failed parse.

### 4.2 `ParserProfile` — the swappable model interface

```python
@dataclass(frozen=True)
class ParserProfile:
    repo_id: str                      # e.g. "fashn-ai/fashn-human-parser"
    revision: str                     # an immutable commit SHA, never "main"
    input_size: tuple[int, int]       # (width, height) the model was trained at
    id2label: Mapping[int, str]       # the FULL expected vocabulary, verbatim from config.json
    upper: frozenset[str]
    lower: frozenset[str]
    full: frozenset[str]
```

Two module-level constants, both `Final`:

| | `FASHN_PROFILE` (default) | `ATR_PROFILE` |
|---|---|---|
| `repo_id` | `fashn-ai/fashn-human-parser` | `mattmdjaga/segformer_b2_clothes` |
| `revision` | `1f80c34dbab321c5730dda5c3fea279fd3e97498` | `584abc1e1d260e23c0fc627c5217a09b2b461046` |
| `input_size` | `(384, 576)` | `(512, 512)` |
| `upper` | `{"top", "dress"}` | `{"Upper-clothes", "Dress"}` |
| `lower` | `{"skirt", "pants", "dress"}` | `{"Skirt", "Pants", "Dress"}` |
| `full` | `{"top", "dress", "skirt", "pants"}` | `{"Upper-clothes", "Dress", "Skirt", "Pants"}` |

Both `revision` values are the `sha` returned by the HF API on 2026-09-16 and are quoted in §2.1's source. **`revision` is never `"main"`** — a model repo that silently changes weights under a pinned pipeline is the same failure class as an unpinned dependency, except it produces different *numbers* instead of an import error.

`_DEFAULT_PROFILE: Final[ParserProfile] = FASHN_PROFILE` — the one-identifier swap of §2.3.

### 4.3 Layer 1: `parse_human()`

```python
def parse_human(
    image_path: Path,
    *,
    profile: ParserProfile = _DEFAULT_PROFILE,
    model_dir: Path | None = None,
) -> ParseResult
```

Behavioral contract, in order:

1. Resolve `model_dir`: explicit argument, else `$MW_PARSER_MODEL_DIR`, else `~/.cache/machine-witchcraft/human-parser/<profile.repo_id with "/" replaced by "--">`. Exactly the `_default_model_path()` resolution order `pose_regions.py` already uses.
2. If the directory does not exist (or lacks `config.json`), raise `ParserModelNotFoundError` carrying the resolved path **and the exact fetch command** — never auto-download (`AUTODOWNLOAD HAZARD`, §5).
3. **Local imports only** — `torch`, `transformers`, `PIL` inside the function body. `numpy` may be module-scope; it is already a hard dependency. Wrap `ImportError` in `GarmentParseError` naming `requirements-parser.txt` and **all three** of `torch`, `torchvision`, `transformers`, mirroring the `mediapipe` message verbatim in shape. Because `torchvision`'s absence does **not** raise until step 4 (see §4.1's `IMPORT DISCIPLINE`), this step must **also** `import torchvision` explicitly — even though nothing in this module references it — so the missing dependency is reported here, with a fix, rather than escaping from inside `transformers` as an unattributed `ImportError` mid-derivation. That import exists solely to convert a late confusing failure into an early clear one; **do not remove it as unused**, and say so in a comment beside it.
4. Load with `SegformerForSemanticSegmentation.from_pretrained(model_dir, local_files_only=True)` and `SegformerImageProcessor.from_pretrained(model_dir, local_files_only=True)`. (Both kwargs verified present in the installed `transformers 5.17.0` — §11.1. This is the call that raises if `torchvision` is missing, which is why step 3 pre-empts it.)
5. **Verify the loaded `model.config.id2label` equals `profile.id2label` exactly.** Mismatch → `GarmentParseError` naming both vocabularies. This is the `LABEL-VOCAB HAZARD` guard and it costs one comparison.
6. Open with Pillow, `.convert("RGB")`, record `(orig_w, orig_h)`.
7. **Resize to `profile.input_size` ourselves** with `Image.Resampling.BOX`, then call the processor with `do_resize=False` (§2.4). Deterministic, owned, and matches FASHN's documented training-time `INTER_AREA`.
8. `with torch.no_grad(): logits = model(**inputs).logits` — shape `(1, 18, H/4, W/4)`.
9. **Bilinearly interpolate the logits to `(orig_h, orig_w)`, *then* `argmax(dim=1)`.** Never the other way round (`LOGIT-UPSAMPLE HAZARD`, §5).
10. Return `ParseResult(labels=<uint8 (orig_h, orig_w) ndarray>, id2label=dict(profile.id2label), image_path=image_path)`.
11. `logger.info` one provenance line: image path, profile `repo_id`, `revision`, original size, and the per-class pixel fraction for every class above 0.1%. This is the line the operator reads when a derivation looks wrong, and it is the single highest-value diagnostic in the module.

Raises: `ParserModelNotFoundError`; `GarmentParseError` on missing deps, vocabulary mismatch, or an unreadable/non-image file (wrapped `from e`, **never swallowed**).

### 4.4 Layer 2: pure geometry

```python
def class_ids_for(id2label: Mapping[int, str], names: Iterable[str]) -> frozenset[int]
def class_mask(labels: NDArray[np.uint8], ids: frozenset[int]) -> NDArray[np.bool_]
def mask_to_bbox(
    mask: NDArray[np.bool_],
    *,
    trim: float,
    margin_x: float,
    margin_top: float,
    margin_bottom: float,
    min_coverage: float,
    min_extent: float,
    kind: str,
    image_path: Path,
) -> tuple[float, float, float, float]
```

`class_ids_for()` resolves **by name**, raising `GarmentParseError` naming the unknown name and listing the available vocabulary. Integer class ids appear **nowhere** outside `ParserProfile.id2label`.

`mask_to_bbox()`, in order — this is the single place every clamp and every rejection lives, the analogue of `joints_to_bbox()`:

```
1. coverage = mask.sum() / mask.size
   coverage < min_coverage  ->  GarmentNotFoundError (message carries coverage,
   min_coverage, mask pixel count, image_path, kind)

2. Percentile-trimmed extent, per axis, in pixels:
      col_counts = mask.sum(axis=0)          # length W
      row_counts = mask.sum(axis=1)          # length H
      x0_px, x1_px = trimmed_span(col_counts, trim)
      y0_px, y1_px = trimmed_span(row_counts, trim)
   where trimmed_span() walks the cumulative sum and returns the first index
   whose cumulative share exceeds `trim` and the last whose remaining share
   exceeds `trim`. AXIS-ORDER HAZARD: columns are axis 1 and give x; rows are
   axis 0 and give y.

3. Normalize:  x0 = x0_px / W,  x1 = (x1_px + 1) / W,  same for y with H.

4. Margins, as fractions of the MASK'S OWN normalized extent (scale-invariant,
   the same discipline torso_h gives pose_regions.py):
      mw = x1 - x0;  mh = y1 - y0
      x0 -= margin_x * mw ;  x1 += margin_x * mw
      y0 -= margin_top * mh ;  y1 += margin_bottom * mh

5. Clamp all four edges to [0, 1].

6. w = x1 - x0 ; h = y1 - y0
   w < min_extent or h < min_extent  ->  DegenerateRegionError (message carries
   pre-clamp box, post-clamp box, coverage, and image_path)

7. return (x0, y0, w, h)
```

**Why percentile trimming and not connected components.** A spurious garment blob (a shirt on a background figure, a reflection) would drag the bbox to the frame edge. Connected-component labelling fixes that properly — and costs either a new `scipy` dependency or ~25 lines of union-find we would own and could get wrong. Percentile trimming is four lines of `numpy`, needs no new dependency, and additionally handles the *scattered speckle* failure that component labelling does not (many tiny blobs, each its own component). It does not handle one large spurious blob — but `parse_human()`'s single-subject framing and the operator's eyes already cover that, and §10 records the revisit trigger. Choose the four-line version.

**Why margins at all, when segmentation is supposed to be exact.** Because it is not. ATR's own published numbers: Upper-clothes IoU 0.78, Skirt 0.65, **Dress 0.55**. Boundaries are approximate and they are *worst on thin high-frequency structures* — straps, hems, drape edges — which is exactly where the observed artifacts live. A garment-removal mask that does not fully contain the garment's soft edge leaves the fringe the crop-and-stitch spec §6.2 describes. Margins buy containment, and §4.2 of that spec makes a wider box **nearly free in resolution terms** under crop-and-stitch. Widening is now the cheap lever; use it.

### 4.5 Margin defaults — starting points, not findings

Stated in the repo's own idiom: these are argued, not measured, and §9's tuning loop converges them.

| wrapper | `margin_x` | `margin_top` | `margin_bottom` | rationale |
|---|---|---|---|---|
| `derive_upper_garment_region` | `0.08` | `0.10` | `0.15` | Top is larger than x because straps are the thinnest structure in the mask and thin structures are where IoU is worst. Bottom is largest because a hem sits against bare skin with low contrast, and because the bottom edge is where the §1 bug's second-largest error was. |
| `derive_lower_garment_region` | `0.10` | `0.08` | `0.20` | Bottom is the largest number in the module and the one most in need of tuning — a draping skirt's lower hem is the softest boundary the parser sees (Skirt IoU 0.65), and under-covering it *is* crop-and-stitch §2.4's failure (3). Reduce it first if thigh smearing appears. Top is smallest: a waistband against a `belt`/`torso` boundary is the crispest edge here. |
| `derive_full_garment_region` | `0.08` | `0.10` | `0.15` | Same as upper; a full-length dress's hem sits against legs or background, both higher-contrast than skin-on-skin. |

Shared defaults: `trim = 0.005`, `min_coverage = 0.005`, `min_extent = 0.02`.

- `min_extent = 0.02` is **copied deliberately** from `pose_regions._DEFAULT_MIN_EXTENT` and for the same reason (crop-and-stitch spec: a 1-pixel sliver is a full extra sampler pass that accomplishes nothing and still bills). Two modules, same number, same rationale — and `garment_regions` defines its own constant rather than importing it, per §3.1's zero-coupling rule. The duplication is intentional and the docstring says so.
- `min_coverage = 0.005` (0.5% of frame). Below this the parser found essentially nothing and any box it produces is noise. Refuse loudly; do not return a confidently-wrong sliver.

**The acceptance target is numeric, from §1's real data:** on the seated-leaning reference, `derive_upper_garment_region()` must return a bbox within **±0.03 per edge** of the known-good `(0.17, 0.27, 0.46, 0.26)`. If the raw garment-mask bbox lands inside that and the margins push it outside, **the margins are wrong and get tuned, not the mechanism**. This is the one falsifiable check that tells us whether the whole thesis holds.

### 4.6 Layer 3: the wrappers

```python
def derive_upper_garment_region(
    image_path: Path,
    text: str,
    *,
    denoise: float,
    parsed: ParseResult | None = None,
    profile: ParserProfile = _DEFAULT_PROFILE,
    margin_x: float = 0.08,
    margin_top: float = 0.10,
    margin_bottom: float = 0.15,
    trim: float = 0.005,
    min_coverage: float = 0.005,
    min_extent: float = _DEFAULT_MIN_EXTENT,
    model_dir: Path | None = None,
    **region_kwargs: Any,
) -> DetailRegionSpec
```

`derive_lower_garment_region()` and `derive_full_garment_region()` are identical but for their margin defaults and the class set they pass down.

Contracts carried over verbatim from `pose_regions.py`, on purpose:

- **`parsed=` wins over `image_path`.** If given, `parse_human()` is not called and the image is never opened — so one parse serves all three wrappers. `image_path` is still required, for provenance in logs and error messages.
- **`**region_kwargs` forwarded verbatim** to `DetailRegionSpec` (`feather`, `grow_mask_by`, `cfg`, `steps`, `crop_padding`, `target_size`). This module has no opinion on them, with the same one exception `pose_regions.py` documents: `grow_mask_by` re-inflates the rect at apply time. That caveat **inverts** here and the docstring must say so — a joint-derived box was carefully *inset* and `grow_mask_by` partly undid it, so `<= 4` was advised; a garment-derived box is deliberately *outset* and `grow_mask_by` is aligned with its intent, so the usual `8-16` is fine.
- **One `logger.info` provenance line per derivation**: image path, kind, profile `repo_id`/`revision`, the resolved class names and ids, raw mask coverage, pre-margin bbox, post-margin bbox. The pre- and post-margin boxes both appear because separating "the parser was wrong" from "my margins are wrong" is the entire tuning loop.

`derive_upper_garment_region()` and `derive_lower_garment_region()` additionally run the dress check (`DRESS-AMBIGUITY HAZARD`, §5) before computing geometry; `derive_full_garment_region()` does not.

---

## 5. Hazards — to be recorded verbatim, greppable, in the module docstring

Same style as `agent/workflow_graph.py`'s six.

**`AUTODOWNLOAD HAZARD`** — `from_pretrained()` **silently downloads ~256 MB over the network by default**. Every load in this module must pass `local_files_only=True`, and a missing model directory must raise `ParserModelNotFoundError` with the fetch command. A library call that quietly fetches a quarter-gigabyte is a surprise in a test run and a hang on a plane — the identical rule Phase 3 §3.4 set for the MediaPipe `.task` asset. Do not "helpfully" add a download fallback.

**`LABEL-VOCAB HAZARD`** — the two supported profiles' integer vocabularies are **incompatible and deceptively similar**. `5` is `Skirt`/`skirt` in both (coincidence); `7` is `Dress` in ATR and `belt` in FASHN. A hardcoded integer is a class-silent bug that produces a plausible box around the wrong garment. Resolve **only** by name through `ParserProfile`, and assert the loaded `model.config.id2label` equals `profile.id2label` at load time. Integer literals for classes appear nowhere but the profile constants.

**`LOGIT-UPSAMPLE HAZARD`** — SegFormer emits logits at **1/4 resolution**. Interpolate the **logits** bilinearly to the original image size and *then* `argmax`. Doing it in the other order and resizing the *label map* either blocks the boundaries (nearest) or invents class ids that were never predicted (bilinear over integers) — and an invented id is a different garment. Both model cards show the correct order; match them.

**`PREPROCESS-RESAMPLE HAZARD`** — `SegformerImageProcessor`'s default resize is PIL LANCZOS/BILINEAR, but FASHN is trained with `cv2.INTER_AREA` (their README says so explicitly). This module resizes to `profile.input_size` itself with `Image.Resampling.BOX` (an exact box-average) and passes `do_resize=False`. Do not "simplify" by letting the processor resize — the difference shows up exactly at garment boundaries, which is the only thing this module measures.

**`AXIS-ORDER HAZARD`** — `ParseResult.labels` is `(H, W)`; `DetailRegionSpec.bbox` is `(x, y, w, h)`. `x` comes from **axis 1**, `y` from **axis 0**. A transpose here produces a box that is confidently, symmetrically wrong and looks like a segmentation failure. Pinned by a non-square-array test.

**`DRESS-AMBIGUITY HAZARD`** — a one-piece dress is a **single** class spanning both halves of the body. `derive_upper_garment_region()` on a dress-wearing subject returns a full-length box; so does `derive_lower_garment_region()`. Both are plausible-looking and both are wrong. Guard: if `dress` pixels exceed `_DRESS_DOMINANCE` (0.5) of the selected class union, raise `GarmentAmbiguityError` naming the fraction and directing the operator to `derive_full_garment_region()`. Do not auto-switch — an operator who asked for an upper region and got a full-body one would not notice until the render.

**`ASPECT-RATIO HAZARD`** — inherited verbatim from `agent/pose_regions.py` and **unchanged**: this module never sees the render's target `width`/`height`, so normalized coordinates derived from one aspect ratio are simply wrong on a canvas ComfyUI center-crops to another. Use `pose_regions.assert_canvas_matches()` — from the **caller** (`derive_regions.py`), never from inside this module, which would violate §3.1's zero-coupling rule. In the staged two-pass flow the failure class evaporates: regions are derived from the rendered PNG itself.

**`SYNTHETIC-INPUT` note (not a hazard, a property to understand)** — in the staged flow, pass 2 parses a *rendered, possibly partially-undressed* image. Under `FASHN_PROFILE` this is well-defined: removed garment parses as `torso`, surviving garment as `top`, so a re-derivation after a partial pass produces a **smaller** mask and converges. Under `ATR_PROFILE` bare midriff has no class and the behavior is undefined (§2.3 reason 1). If re-derivation appears to "lose" the region, check which profile is active before suspecting anything else.

---

## 6. ComfyUI graph: **zero changes**, and why that is the right call

### 6.1 Phase 1 is bbox-only. The rectangle just gets correct.

`DetailRegionSpec.bbox` stays a rectangle. `apply_detail_regions()` keeps its exact contract. The `SolidMask`-based mask construction is untouched. **No file under `agent/` changes except the new module, `agent/models.py`'s docstring (§7.2), and `agent/pose_regions.py`'s docstring (§3.3).**

Node table for this change:

| node id range | change |
|---|---|
| `0-99`, `100-199`, `200-219`, `220-229`, `250-349` | **none** |

The argument, since "segmentation gives a mask, so obviously feed the mask" is the reflexive answer:

1. **The measured evidence says a correct rectangle is sufficient.** The hand-corrected rect `(0.17, 0.27, 0.46, 0.26)` produced a *clean, seamless* result through the unmodified mechanism. Not "acceptable" — clean. Rectangularity was never the observed defect; the rectangle's *coordinates* were. Building mask compositing now is fixing a problem nobody has measured, which is exactly what YAGNI is for.
2. **A mask is not JSON.** `DetailRegionSpec` is serialized into job configs and into per-render sidecars, and that round-trip is a real contract (`tests/test_image.py` asserts it). A mask becomes a *file reference*, which means: a new asset-upload path in `agent/image.py`, a `LoadImageMask` node per region, and — worst — a job config that no longer fully reproduces its render because it points at an external binary blob that can drift or vanish. The repo's "the config is the record" property is worth more than sub-rectangular precision we have not yet needed.
3. **Feather plus `crop_padding` already soften the rectangle**, and Level 2 (`FaceDetailer`) has been compositing plain feathered *rectangles* successfully on every render for the entire life of the project.
4. **It is strictly additive later.** §7 designs the mask path completely, so adopting it is an afternoon, not a re-derivation.

**This change does NOT trip the crop-and-stitch spec §3.3 revisit trigger.** That trigger is *"non-rectangular/segmentation-derived **masks** entering scope"*. Segmentation-derived **bboxes** are not masks. `_region_rect()` still receives a rectangle it already computes and tests. The custom 14-node build stays correct and `ComfyUI-Inpaint-CropAndStitch` stays unadopted. Record this distinction in `agent/workflow_graph.py`'s docstring as a one-line clarification of the existing trigger — that is the **only** edit this document makes anywhere near that file, and it is a comment.

### 6.2 Inference runs locally, at authoring time. Not as a ComfyUI node. Not on the pod.

The crop-and-stitch spec's reasons against community nodes (fragile custom-node dependency on ephemeral RunPod pods, opaque schema churn, unnecessary when we own the arithmetic) all apply. But there is a **stronger, different** reason here, and it is the one to lead with:

> Wiring segmentation into the ComfyUI graph would move region derivation from **"a number a human reviewed before submitting"** to **"a value computed opaquely at render time on a paid GPU."**

Phase 3 §5.8 named the human-review checkpoint *the actual safety net* for exactly this class of estimation error. A graph-embedded segmenter destroys it: a bad mask becomes a bad render discovered after the bill, with no artifact to inspect and no number to diff against the last good run. Keeping derivation in `derive_regions.py` means the operator sees `(0.17, 0.27, 0.46, 0.26)` printed, alongside the pre-margin box and the coverage fraction, and pastes it deliberately.

Operationally this also preserves the properties the repo has paid to keep:

- **The pod stays a bare ComfyUI install.** Zero custom nodes added, zero Python packages added to the pod image.
- `torch` + `transformers` are **local-Mac-only**, exactly like `mediapipe`. A 64M-param SegFormer on an M5 Pro over a 768×1152 image is a couple of seconds on CPU, less on MPS. This is a once-per-pose operation in a human tuning loop, not a per-render cost.
- Per-derivation cost is $0 — it never touches a GPU we pay for.

---

## 7. Designed, not built: the mask path (Phase 2), with its trigger

Specified now so that adopting it later is mechanical, and so the reader knows it was considered rather than missed. **The coder does not build any of this.**

**Trigger — build it when, and only when, this is observed:** a garment-derived *rectangle*, correctly placed and with margins tuned, still produces a visible artifact **because of content inside the rectangle but outside the garment** — concretely, a raised limb or the background showing between a draping skirt's hem and the leg, altered by the region sampler at a denoise the garment needs. That is the one failure a tighter rectangle cannot fix. Anything else — a fringe, a seam, a box in the wrong place — is a margin or a `feather` problem.

**The design, when triggered:**

- `DetailRegionSpec` gains `mask_image: str | None = None` — a server-side filename, resolved by `FluxBackend.generate()` the same way `ControlNetSpec.image_path` already is, so `workflow_graph` stays I/O-free. `bbox` **remains required**: it still drives the crop rect, the tile size, and every clamp. The mask only refines *what inside the crop gets sampled*.
- Two nodes per region, at offsets **`+14` and `+15`** — precisely the headroom the crop-and-stitch spec §4.5 deliberately reserved ("30% headroom so a future addition isn't a re-plan"). It pays off here:
  - `+14` `LoadImageMask` (core) — loads the uploaded mask PNG as a `MASK`.
  - `+15` `MaskComposite` `operation="multiply"` (core) — multiplies the loaded mask against the existing feathered rect mask from `+5`.
- `+7` (`SetLatentNoiseMask`) and `+13` (`ImageCompositeMasked`) rewire from `+5` to `+15`. Everything else is unchanged. Still **zero custom nodes**.
- Both mask and rect must be in *tile* coordinates — the mask PNG is full-canvas, so it needs an `ImageCrop`+`ImageScale` matching `+0`/`+1` before `LoadImageMask`'s output can be composited. **This is the real cost of the mask path** and the reason it is not Phase 1: it doubles the crop geometry's surface, and every one of the `AXIS-SCALE` / `CROP-BOUNDS` / `FEATHER-SCALE` hazards acquires a second instance.
- `agent/garment_regions.py` gains one function, `write_garment_mask(parsed, classes, out_path) -> Path`. Layer 2 already computes the boolean mask; this only writes it as an 8-bit PNG.

**At that point, and not before, the crop-and-stitch §3.3 revisit trigger genuinely fires** and `ComfyUI-Inpaint-CropAndStitch` deserves a real re-evaluation, because mask→bbox derivation with hole-filling and hi-pass becomes actual work.

---

## 8. Files, functions, and the implementation brief

### 8.1 `agent/garment_regions.py` — new

| symbol | kind | contract |
|---|---|---|
| module docstring | — | Three-layer split, `IMPORT DISCIPLINE` section (verbatim in shape from `pose_regions.py`), and all eight §5 hazards |
| `ParserProfile` | frozen dataclass | §4.2's five fields |
| `FASHN_PROFILE`, `ATR_PROFILE` | `Final[ParserProfile]` | §4.2's table, revisions pinned to the §2.1 SHAs |
| `_DEFAULT_PROFILE` | `Final[ParserProfile]` | `= FASHN_PROFILE`. The one-identifier swap |
| `ParseResult` | frozen dataclass | `labels: NDArray[np.uint8]` `(H, W)`, `id2label: dict[int, str]`, `image_path: Path` |
| `GarmentParseError` | Exception | Base class for every failure in this module |
| `ParserModelNotFoundError` | `GarmentParseError` | Message carries the resolved dir **and** the fetch command |
| `GarmentNotFoundError` | `GarmentParseError` | Coverage below `min_coverage`; message carries coverage, threshold, pixel count |
| `GarmentAmbiguityError` | `GarmentParseError` | Dress dominance; message names the fraction and `derive_full_garment_region()` |
| `DegenerateRegionError` | `GarmentParseError` | Post-clamp sliver; message carries pre-clamp box, post-clamp box, coverage |
| `parse_human()` | layer 1 | §4.3's eleven steps |
| `class_ids_for()` | layer 2, pure | Name→id, raises on unknown, lists the vocabulary |
| `class_mask()` | layer 2, pure | `np.isin(labels, list(ids))` |
| `mask_to_bbox()` | layer 2, pure | §4.4's seven steps. **The only place clamping and rejection live** |
| `_derive_garment_region()` | private | Shared composition core |
| `derive_upper_garment_region()` | layer 3 | `{top, dress}`, §4.5 margins, dress check |
| `derive_lower_garment_region()` | layer 3 | `{skirt, pants, dress}`, §4.5 margins, dress check |
| `derive_full_garment_region()` | layer 3 | `{top, dress, skirt, pants}`, §4.5 margins, **no** dress check |

Every public function gets a Google-style docstring with `Args`/`Returns`/`Raises`, matching `pose_regions.py`'s density. **No bare `except`. No `except: pass`. Every wrapped exception uses `raise ... from e`.**

### 8.2 `derive_regions.py` — extended, one required flag

Add `--source {pose,garment}`, **required, no default**, plus `--garment {upper,lower,full}` (default `upper`), `--profile {fashn,atr}` (default `fashn`), `--margin-x`, `--margin-top`, `--margin-bottom`, `--trim`, `--model-dir`.

**`--source` is required and this breaks existing invocations on purpose.** The finding of this document is that *silently defaulting to joint-anchored geometry is what produced a confidently-wrong rectangle*. A required flag makes the choice conscious once per invocation and costs the operator fourteen characters. Passing a pose-only flag (`--x-inset`, `--top-drop`, `--bottom-extend`, `--hip-x-inset`, `--up-extend`, `--down-extend`, `--min-visibility`, `--model`) with `--source garment` — or a garment-only flag with `--source pose` — is a hard `parser.error()`, not a silent ignore.

One script, not two, because the operator-facing contract (the `"base_image"` + `"detail_regions"` JSON fragment, the aspect-ratio guard, provenance to stderr, `--json` pipeability) is identical and two scripts would let it drift. The aspect-ratio guard still calls `pose_regions.assert_canvas_matches()` — from here, the caller, per §5.

The garment path parses **once** and derives every requested region from that single `ParseResult`, mirroring how the pose path already shares one `detect_joints()` call.

### 8.3 `tools/fetch_parser_model.sh` — new

Direct sibling of `tools/fetch_pose_model.sh`: same header comment shape, same `$MW_PARSER_MODEL_DIR` → `~/.cache/machine-witchcraft/human-parser/<repo>` resolution order, idempotent, and it must accept the profile as an argument so **both** models are fetchable (`fashn` default, `atr` alternate) — otherwise §2.3's "flip the constant and ship" escape hatch is blocked by a missing download. Pins `--revision` to the profile's SHA.

### 8.4 `requirements-parser.txt` — new, and **not** installed by CI

```
# Clothing-segmentation detail regions. LOCAL-MAC-ONLY -- never installed on
# the pod, never installed in CI. agent/garment_regions.py's torch/torchvision/
# transformers imports are local to parse_human(); the geometry layer needs only
# numpy and is fully tested without these. See docs/superpowers/specs/
# 2026-09-16-clothing-segmentation-regions.md sections 4.1 and 6.2.
torch>=2.14,<3
transformers>=5.17,<6

# NOT optional, and NOT a transitive dependency of transformers. Under the
# pinned transformers 5.x, SegformerImageProcessor is torchvision-BACKED:
# transformers/models/segformer/image_processing_segformer.py line 25 is a
# module-scope `import torchvision.transforms.v2.functional as tvF`, and the
# class is built on `TorchvisionBackend`. transformers' lazy-import machinery
# lets `from transformers import SegformerImageProcessor` SUCCEED without
# torchvision installed and then raises ImportError at .from_pretrained() call
# time. Omitting this line does not break the import; it breaks the first real
# parse. See this spec's section 11's torchvision risk entry.
torchvision>=0.29,<1
```

All three versions are pinned against what is **already installed or dry-run-verified against `.venv` today** (`torch 2.14.0`, `transformers 5.17.0`, both the current PyPI releases on 2026-09-16; `torchvision>=0.29,<1` confirmed by backend-dev to resolve cleanly against `torch>=2.14,<3` with no conflicts) — the same "present by accident of something else installing them, pin it explicitly" situation `pillow`/`numpy` were in, except `torchvision` is not present at all and would otherwise be discovered by a failed derivation rather than by a failed install. Add a two-line pointer to this file in `requirements.txt`; do **not** merge them.

### 8.5 `agent/models.py` — docstring only, no schema change

`DetailRegionSpec` gains **no fields**. Its class docstring gains a short paragraph noting that `bbox` provenance now has three sources (hand-authored, `pose_regions`, `garment_regions`) and that the model still has no opinion on provenance. **`_check_bbox_in_bounds` is untouched.** No migration, no sidecar change, no job-config change.

### 8.6 `agent/pose_regions.py` — docstring only

§3.3's `GARMENT REGIONS` block plus the two one-line pointers, carrying §1's numbers.

### 8.7 `agent/workflow_graph.py` — one comment line

The §6.1 clarification that segmentation-derived *bboxes* do not fire the §3.3 revisit trigger; only segmentation-derived *masks* do.

---

## 9. Test strategy

Repo pattern, exactly: pure-arithmetic tests, no GPU, no pod, no model asset in the default run.

### 9.1 `tests/test_garment_regions.py` — new. This is where the value is.

**Import discipline** (the highest-value test in the file, mirroring `test_pose_regions.py`'s):

- `agent.garment_regions` imports cleanly and **none of `torch`, `torchvision`, or `transformers` is bound at module scope**, asserted by inspecting `sys.modules` after a fresh import. All three are named explicitly; asserting only `torch` would pass trivially on a machine where `torchvision` is absent anyway, which is exactly the machine CI runs on. If this fails, CI needs a multi-gigabyte install and the whole design's cost model collapses.
- Every layer-2 function is callable with only `numpy` present.

**`mask_to_bbox()` geometry** — hand-built `uint8`/`bool` arrays, every number worked out in the test's own comment:

- **Fully-worked known case.** A `100 × 60` (H × W) array with `True` at rows 20–49, cols 10–39. Assert all four returned floats against hand-computed values including margins. One fully-worked case beats five approximate ones.
- **`AXIS-ORDER HAZARD` pin.** A deliberately **non-square** array with a **non-square** mask (e.g. `120 × 40`, mask 10 wide × 60 tall). A transposed implementation must fail. Docstring cites the hazard.
- **Margins are fractions of the mask's own extent, not of the canvas.** Two masks of different sizes at the same margin produce boxes whose margin *pixels* differ proportionally. Pins the scale-invariance property.
- **Asymmetric top/bottom margins** actually differ: `margin_top=0.0, margin_bottom=0.5` moves only the bottom edge.
- **Percentile trim:** a mask with a clean block plus 3 stray `True` pixels at the far corner. At `trim=0.0` the bbox reaches the corner; at `trim=0.005` it does not. This is the only test that proves the trim does anything.
- **Clamping:** a mask flush against row 0 and the last column, with generous margins → `0.0 <= x`, `x + w <= 1.0`, same for y. Never a box outside the unit canvas — and therefore never a `DetailRegionSpec` that `_check_bbox_in_bounds` rejects. Table-driven over many mask positions and margins.
- **Empty mask** → `GarmentNotFoundError`; **below `min_coverage`** → `GarmentNotFoundError`; **post-clamp sliver** → `DegenerateRegionError`. Each message asserted to contain the numbers that make it diagnosable.

**`class_ids_for()` / `class_mask()`:**

- Round-trips both profiles' full `id2label`; unknown name → `GarmentParseError` whose message lists the vocabulary.
- **`LABEL-VOCAB HAZARD` pin:** assert `FASHN_PROFILE.id2label[7] == "belt"` and `ATR_PROFILE.id2label[7] == "Dress"`, with a docstring saying why this test exists. Anyone who hardcodes a `7` sees this test.
- **Profile self-consistency, both profiles:** every name in `upper`/`lower`/`full` exists in that profile's `id2label`; both `revision` strings are 40-char hex; both have exactly 18 classes. Cheap, and catches a typo in a constant that would otherwise surface as a runtime error after a 256 MB download.

**Layer 3 wrappers** — driven by a hand-built `ParseResult`, so no model, no image, no I/O:

- `derive_upper_garment_region(..., parsed=<hand-built>)` on a nonexistent path does **no I/O** and returns a `DetailRegionSpec` (mirrors `test_derive_torso_region_with_joints_does_no_io`).
- Upper and lower on the same `ParseResult` select **different** class unions and return different boxes.
- `**region_kwargs` (`feather`, `grow_mask_by`, `cfg`, `steps`, `crop_padding`, `target_size`) pass through verbatim.
- **`DRESS-AMBIGUITY HAZARD` pin:** a `ParseResult` that is 80% `dress` → `derive_upper_garment_region()` raises `GarmentAmbiguityError` naming `derive_full_garment_region()`, while `derive_full_garment_region()` succeeds on the same input.
- Both profiles produce the **same** bbox from equivalent hand-built label arrays. Proves the profile abstraction is genuinely a vocabulary swap and nothing else.

**Marked `slow`** (amend the existing marker's description in `pyproject.toml` to cover the parser asset too): one real `parse_human()` run against the §1 reference image, asserting the §4.5 acceptance target — bbox within ±0.03 per edge of `(0.17, 0.27, 0.46, 0.26)`. This is the falsifiable check for the whole thesis, and it must be skipped cleanly (not error) when the model directory is absent.

### 9.2 `tests/test_pose_regions.py` — zero changes

If any test here needs editing, a contract was broken that this document did not intend to break. Same rule the crop-and-stitch spec set for its own carry-forwards.

### 9.3 `tests/test_workflow_graph.py`, `tests/test_models.py`, `tests/test_image.py` — zero changes

`agent/workflow_graph.py` is unmodified and `DetailRegionSpec`'s schema is unmodified. **Any diff in these three files means the change grew beyond its spec** — that is the tripwire, and it is worth stating as a review instruction rather than a test.

### 9.4 Not tested, deliberately

- **Segmentation quality.** Whether the parser finds the right garment is the model's business, empirical, and human-rated. §9's rollout covers it; a unit test asserting a neural network's output is a test of the weights, not of us.
- **`transformers` / `torch` semantics.** Vendor code. What is ours is the resize we perform, the interpolate-then-argmax order, and the vocabulary assertion — and §9.1 covers the parts of those that can be tested without weights.
- **Anything needing a model download in the default CI run.**

---

## 10. Rollout and operations

### 10.1 Order of operations

1. **CI green — ruff, mypy (strict), pytest — before any review agent runs.** Iron Gate, zero exceptions. CI must be green **without** `requirements-parser.txt` installed; that is itself the §4.1 property under test.
2. `bash tools/fetch_parser_model.sh fashn`. Confirm `parse_human()` loads with `local_files_only=True` and that `model.config.id2label` matches `FASHN_PROFILE.id2label` exactly. **If it does not, stop and amend this document's §4.2 table rather than adapting in code** — a table in a spec that disagrees with the model it describes is worse than no table.
3. **The §1 reference image, `--source garment --garment upper`.** Compare the printed bbox against the known-good `(0.17, 0.27, 0.46, 0.26)`. This is the head-to-head that answers whether the thesis holds.
   - Within ±0.03 per edge → the mechanism works; proceed.
   - Raw mask bbox close but post-margin box off → **tune §4.5's margins**, not the mechanism. The provenance log prints both boxes precisely so this distinction is one line of reading.
   - Raw mask bbox itself wrong → **flip `_DEFAULT_PROFILE` to `ATR_PROFILE`** (fetch with `tools/fetch_parser_model.sh atr`), re-run, and compare. This is §2.3's escape hatch and step 3 is where it is exercised, before anything is rendered.
4. **Render the upper case** at the same seed and denoise as the §1 failure render. Compare side by side with both the joint-derived render and the hand-corrected-bbox render. Three images, same seed.
5. **Only then the lower/skirt case** — the crop-and-stitch spec §6.3's still-open failure (3) — with step 4's result as a known-good control (§3.4).
6. **Classify the strap outcome** per crop-and-stitch §6.2: fringe gone, or fringe resolved into a clean strap. Write down which. A correct garment bbox should now *contain* the strap rather than bisect it, which was that section's stated precondition.
7. Only after 4–6 are recorded, consider §7's mask path — and only if its named trigger actually fired.

### 10.2 Deployment strategy

There is nothing to deploy. This ships as a new local module plus an operator CLI flag; no pod image change, no ComfyUI change, no schema change, no persisted state. **Reversibility is `git revert` on a single commit**, and it is the appropriate granularity — no data at rest, no migration, and existing job configs are untouched because `DetailRegionSpec` is unchanged.

**No feature flag.** A boolean selecting between two derivation strategies means both paths stay maintained and the wrong one gets left on by a copied invocation. The selector already exists and is better: `--source`, required, chosen consciously per run (§8.2).

### 10.3 Operational excellence

**No metrics system exists in this repo and none should be added for this.** It is a batch pipeline one operator runs by hand; an alerting story would be theater. The crop-and-stitch spec §8.3 made this call and it stands. What this change adds instead is **provenance in the logs and in the sidecar**, which is the observable surface that actually gets read.

Concrete SLOs, such as they honestly are for a single-operator local tool:

| thing | target | how it is observed | what it means when it breaks |
|---|---|---|---|
| `parse_human()` wall clock, 768×1152, M5 Pro | < 10 s CPU, < 3 s MPS | the `logger.info` line timestamps | A minutes-long parse means the model loaded on the wrong device or a 2048px image was passed. Check the logged original size first. |
| Model load | once per `derive_regions.py` invocation | one load line in the log | More than one load per invocation means a wrapper re-parsed instead of reusing `parsed=`. Costs seconds, and is a correctness smell: two parses of the same image should be identical but need not be. |
| Garment coverage | 2–25% of frame | logged per derivation | `< min_coverage` raises. **0.5–2% is the dangerous band**: it does not raise but almost certainly means the parser found a fragment. Eyeball the box. |
| Post-margin box vs. pre-margin box | growth ≤ ~35% per axis | both logged | Larger growth means margins are doing more work than the parser, which inverts the point of this spec. |
| Per-class pixel fractions | — | logged for every class above 0.1% | The single highest-value diagnostic. A `dress` fraction where a `top` was expected explains a full-length box instantly. |

**Cost:** unchanged. Derivation never touches a paid GPU. Render cost is identical — the same crop-and-stitch subgraph, the same 5-region cap, one extra sampler pass per region.

---

## 11. Risks

- **FASHN underperforms and this is only discovered after several renders (medium impact, mitigated by sequencing).** It publishes no IoU. Mitigated by rollout step 3, which is a **pure comparison against a known-good number and costs zero GPU time**, and by the one-identifier profile swap. This is the main reason step 3 precedes step 4.
- **Margins become the new `x_inset` (medium, insidious).** If per-pose margin tuning starts, the same trap has been re-entered one level up. The difference is that margins correct a *known bounded* error (boundary IoU) rather than estimating an *unbounded* one (garment extent from bone positions), so they should converge to one value across poses. **If they do not — if pose A needs `margin_bottom=0.15` and pose B needs `0.40` — that is evidence the parser is failing on pose B, not that margins need to be per-pose.** Say so in the docstring.
- **Hardcoded class integer (high impact, silent, plausible).** A `7` typed from one model card while the other profile is active segments belts instead of dresses and returns a confident, wrong box. Mitigated by the `LABEL-VOCAB HAZARD` block, the load-time `id2label` assertion, and §9.1's deliberate `[7]` test.
- **Transposed axes (high impact, symmetric, looks like a model failure).** Mitigated by the non-square test in §9.1 — which must use a non-square *array* **and** a non-square *mask*, because a square either would let a transpose pass.
- **`argmax` before upsample (medium, subtle).** Blocky boundaries at 1/4 resolution read as "segmentation is imprecise" and will be misdiagnosed as a model-quality problem. Mitigated by the `LOGIT-UPSAMPLE HAZARD` block; both model cards show the correct order.
- **`local_files_only` omitted (low impact, annoying, embarrassing).** A quarter-gigabyte silently downloaded mid-test-run. Mitigated by the `AUTODOWNLOAD HAZARD` block.
- **`torchvision` is a present-day hard dependency of `SegformerImageProcessor`, and its absence fails LATE (medium impact, confusing, and already real).** This is **not** a future-`transformers` concern. Under the pinned `transformers 5.17.0` — verified in `.venv` on 2026-09-16 — `SegformerImageProcessor` has been refactored onto a `TorchvisionBackend`, with `import torchvision.transforms.v2.functional as tvF` at **module scope** on line 25 of `transformers/models/segformer/image_processing_segformer.py`. `torchvision` is **not** currently installed in `.venv` and is **not** pulled in transitively by `transformers`.

  The failure mode is the problem, not the dependency. `transformers` resolves public names lazily, so `from transformers import SegformerImageProcessor` **succeeds** without `torchvision`, and the `ImportError` is deferred to the `.from_pretrained()` **call**. A fresh `pip install -r requirements-parser.txt` followed by `tools/fetch_parser_model.sh` would therefore install cleanly, download 256 MB successfully, and then fail on the first real derivation with an error that points into `transformers` internals rather than at a missing line in our own requirements file.

  Mitigated in three places, deliberately overlapping because each covers a different discovery moment: (a) `torchvision>=0.29,<1` pinned in `requirements-parser.txt` (§8.4) with a comment explaining why it looks unused — backend-dev confirmed it resolves cleanly against `torch>=2.14,<3` via `pip install --dry-run`; (b) the explicit, deliberately-unused `import torchvision` in `parse_human()`'s dependency check (§4.3 step 3), which converts the late unattributed failure into an early attributed one naming `requirements-parser.txt`; (c) the `IMPORT DISCIPLINE` docstring block (§4.1). **Do not "clean up" (b) as an unused import** — that is precisely the change that re-opens this.

- **A future `transformers` major moves or renames `SegformerImageProcessor` (low, loud, hypothetical — unlike the item above).** Both classes import cleanly today and `from_pretrained` exposes `local_files_only` and `revision` (verified — §11.1). The `<6` upper bound in §8.4 is the wall against this; a breach would surface as an `ImportError` at derivation time on a local Mac, never as a bad render, and the migration would be to `AutoImageProcessor`.
- **The garment still does not disappear (the actual open question, and not this document's success criterion).** Crop-and-stitch §6.1 already named the next hypothesis if resolution was not the obstacle: **the model prior**, whose lever is a content LoRA or an inpaint-specialized checkpoint — a different spec. This document removes the *second* confound (region coverage). If a correct, generous, segmentation-derived box at adequate resolution still leaves the garment, the remaining variable is the prior, and that conclusion becomes trustworthy for the first time. **That is the real deliverable here.**
- **A spurious garment blob drags the bbox (low today, named for later).** Percentile trimming handles speckle, not one large false region. Revisit trigger: if a background figure or poster is ever observed producing a bad box, add connected-component selection to layer 2 — pure, testable, ~25 lines, no new dependency. Not before.

### 11.1 What was verified live, and what backend-dev must feasibility-review

**Verified by the author on 2026-09-16 against live sources — not recalled, not assumed:**

| claim | source |
|---|---|
| Both repos exist, are public, non-gated, `SegformerForSemanticSegmentation` | `huggingface.co/api/models/{repo}` |
| Both `id2label` maps, verbatim, 18 classes each | each repo's raw `config.json` |
| Input sizes `512` (square) and `{384, 576}` | each repo's raw `preprocessor_config.json` |
| Both `revision` SHAs | the `sha` field of each API response |
| ATR per-class IoU table, and FASHN publishing none | each repo's raw `README.md` |
| FASHN's `cv2.INTER_AREA` vs PIL LANCZOS caveat | FASHN `README.md`, verbatim |
| Both licenses are the NVIDIA SegFormer license | both `README.md` front-matter |
| `torch 2.14.0` / `transformers 5.17.0` installed locally and current on PyPI | `.venv`, `pypi.org/pypi/{pkg}/json` |
| `SegformerForSemanticSegmentation`, `SegformerImageProcessor`, `AutoModelForSemanticSegmentation`, `AutoImageProcessor` all import on `transformers 5.17.0`; `from_pretrained` exposes `local_files_only` and `revision` | executed in `.venv` |
| `SegformerImageProcessor` is torchvision-backed under `transformers 5.17.0` — module-scope `import torchvision.transforms.v2.functional as tvF` at line 25, class built on `TorchvisionBackend`; `torchvision` **absent** from `.venv` | read from the installed `transformers/models/segformer/image_processing_segformer.py` |

### 11.2 Backend-dev feasibility review — outcome (Linear MAC-22)

**Conditional sign-off received and the condition has been discharged in this revision.** All five items below were confirmed feasible against real measurements; one blocking gap was found and is now amended into §4.1, §4.3, §8.4, and §11.

**The gap (fixed):** `torchvision` missing from `requirements-parser.txt`. Independently re-verified by the author before amending — see the last row of §11.1's table. Full treatment in §11's torchvision risk entry; the non-obvious part is that it fails at **call** time, not import time, so it would have been discovered by a failed derivation after a successful install and a 256 MB download.

| # | item | outcome |
|---|---|---|
| 1 | Runtime of `parse_human()` on a 768×1152 render | **Confirmed, and better than estimated: ~0.04 s/image on MPS.** §10.3's `< 3 s` MPS target stands as a generous ceiling and is intentionally not tightened to the measurement — it is a regression tripwire, not a benchmark. |
| 2 | `do_resize=False` + hand-rolled `Image.Resampling.BOX` through `SegformerImageProcessor` on `transformers 5.17.0` | Confirmed working; normalization still applied, tensor shape as expected. §4.3 step 7 stands unamended. |
| 3 | `NDArray[np.bool_]` / `NDArray[np.uint8]` under `mypy --strict` | Clean. §8.1's signatures stand unamended. |
| 4 | Revision-pinned multi-file HF fetch without a new top-level dependency | Confirmed via `huggingface_hub` (already a `transformers` transitive dep), `snapshot_download` with `revision=`. No addition to `requirements.txt`. |
| 5 | `derive_regions.py` `--source` required-flag change | Confirmed to break no existing callers. |

Also re-verified byte-for-byte by backend-dev with no discrepancies: both `id2label` maps, both revision SHAs, the ATR IoU table, and both license texts.

**No further backend-dev review is required on the torchvision point.** Implementation may proceed to a coder.

---

## 12. Success criteria

1. CI green — ruff, mypy strict, pytest — **with none of `torch`, `torchvision`, or `transformers` installed**.
2. `tests/test_pose_regions.py`, `tests/test_workflow_graph.py`, `tests/test_models.py`, and `tests/test_image.py` are **byte-identical to their pre-change state**. Any diff means the change grew beyond this spec.
3. `agent/workflow_graph.py`'s diff is **one comment line** (§8.7). `agent/models.py`'s diff is **docstring-only**. `agent/pose_regions.py`'s diff is **docstring-only**.
4. `mask_to_bbox()` is a pure function whose entire contract is covered by tests needing no model, no image, and no pod — the same standard `joints_to_bbox()` and `_region_crop_geometry()` already meet.
5. Rollout step 3 passes: the §1 reference image yields a bbox within ±0.03 per edge of `(0.17, 0.27, 0.46, 0.26)` — **or** the margin/profile decision it forces is made and written down.
6. The upper case renders and is compared side by side against both prior renders at the same seed, and the outcome is recorded.
7. The lower/skirt case — crop-and-stitch §6.3's still-open failure (3) — is **derived and rendered**, and is either closed or has a written reason why not. It does not stay silently deferred a second time.
8. `derive_regions.py --source garment` produces a paste-ready fragment, and the provenance log lets an operator distinguish "the parser was wrong" from "my margins were wrong" without re-running anything.

Whether the garment actually disappears is **not** a success criterion (§11). It is the next experiment, and this change is what makes that experiment's result interpretable.

---

## 13. Post-implementation amendment — acceptance test failed, root cause revised

**Date:** 2026-09-16, after backend-dev's implementation (clean: ruff, mypy strict, 23 new geometry tests, zero regressions).

§9's rollout step 3 — the falsifiable acceptance target — **failed**, exactly as it was designed to. That is the process working: a zero-GPU numeric check caught this before any conclusion was drawn from a render. This section records the failure, disproves two hypotheses **by measurement**, and gates the fix behind one more measurement that costs nothing.

### 13.1 The observations

| | bbox | vs. known-good |
|---|---|---|
| `derive_upper_garment_region()`, FASHN | `(0.2549, 0.2598, 0.3625, 0.2789)` | x0 off by **+0.085** (tolerance ±0.03) |
| known-good (§1) | `(0.17, 0.27, 0.46, 0.26)` | — |

**Read the four edges separately — this is the single most informative thing in this section, and the summary statistic hides it:**

| edge | FASHN-derived | known-good | error | within ±0.03? |
|---|---|---|---|---|
| y0 | 0.2598 | 0.27 | −0.010 | **yes** |
| y1 | 0.5387 | 0.53 | +0.009 | **yes** |
| x1 | 0.6174 | 0.63 | −0.013 | **yes** |
| x0 | **0.2549** | **0.17** | **+0.085** | **no** |

**Three of four edges pass. One edge, on one axis, on one side, fails.** A uniformly-too-small margin cannot produce that shape of error; it would fail all four.

Two further facts from the coordinator's live diagnosis, both of which are load-bearing:

1. **The segmentation is accurate.** A raw `top`-class mask overlay showed tight, correct boundaries on both cups and both straps, no under- or over-detection. §9.4's "segmentation quality is the model's business" is satisfied; the parser did its job.
2. **Rendering the FASHN bbox as-is failed badly** — "a hugely oversized, anatomically-wrong-scale **single breast** filling almost the whole box, hard visible edges on every side." Worse than the original bug, not merely different.

ATR fallback behaved correctly under the same input: it refused via the `DRESS-AMBIGUITY HAZARD` guard (91.5% of the outfit collapsed into one `Dress` class) rather than returning a wrong box. **That guard earned its place**, and it independently re-confirms §2.3's reason 1 — ATR's vocabulary cannot represent this outfit.

### 13.2 Hypothesis 1 — "the tight box gives the sampler too little context" — **disproved by measurement**

This was the proposed root cause. It is arithmetically false, and the reason is structural rather than incidental.

Running the shipped `_region_rect()` + `_region_crop_geometry()` on both boxes (768×1152, `grow_mask_by=8`, `crop_padding=0.25`, `target_size=1024`):

| | FASHN-derived | known-good |
|---|---|---|
| crop rect (px) | 444 × 506 | 554 × 474 |
| tile | 912 × 1024 | 1024 × 880 |
| upscale | 2.05× | 1.85× |
| **frozen context** | **55.5% of tile** | **55.4% of tile** |

The failing case and the working case give the sampler **the same proportion of frozen context**, to within a rounding error. And this is not a coincidence of these two boxes — it is a theorem about proportional padding:

```
mask_area / crop_area = (gw·gh) / (gw(1+2p) · gh(1+2p)) = 1/(1+2p)²
```

which is **independent of `gw` and `gh` entirely**. Measured across a 6× sweep of box sizes, the context fraction never leaves 55.0–55.5%.

So `crop_padding`-as-a-fraction does **not** have the "compounding smallness" flaw. It has the opposite property: it delivers a **scale-invariant context ratio** by construction. A tighter box gets proportionally the same context, and because the tile is upscaled to `target_size` either way, it gets roughly the same *absolute* context in tile pixels too. **A smaller box cannot starve the sampler of context under this mechanism.** Neither `crop_padding` nor `margin_*` is the differentiator here, and changing either to a fixed value would be changing a knob the measurement has excluded.

**Correction owed to `2026-09-16-flux-crop-stitch-refinement.md` §9.** That document's tile-aspect risk entry claims the problem is "mitigated in practice because `crop_padding` pulls every crop toward squarer." **That claim is false.** Proportional padding is *aspect-preserving* by construction and squares nothing — measured, crop aspect tracks grown-rect aspect to three decimals (`0.876 → 0.877`, `1.171 → 1.169`) across every box tested. That mitigation never existed. Amend that entry; do not leave a false mitigation standing in a hazards section.

### 13.3 Hypothesis 2 — "the tile aspect flipped to portrait" — **real, but too weak to be the cause**

The two tiles do land on opposite sides of square (0.891 vs 1.164), and the crop-and-stitch spec §9 pre-registered exactly this risk ("out of scope until observed"). Tempting, and I nearly credited it.

But the numbers refuse it: **both tiles are within ±20% of square.** Flux renders 912×1024 and 1024×880 reliably every day. A ±20% aspect deviation does not produce "one breast filling the frame." Aspect targeting would be a defensible hardening, but crediting this failure to it would be attributing a catastrophic outcome to a marginal cause — and the crop-and-stitch spec §6 is emphatic that mis-attribution is how a fix gets credited to the wrong change. **Not the cause. Do not build aspect targeting as this failure's fix.**

### 13.4 The revised root cause: **a garment silhouette is not an anatomical unit, and the prompt names anatomy**

What actually differs between the two boxes is not context, not scale, not aspect — it is *what the masked region is a picture of*.

- The known-good box spans x `0.17 → 0.63`, centered at `0.40`. The subject's chest center, from §1's joints, is `(0.260 + 0.539)/2 = 0.40`. It is **symmetric about the chest** and contains the complete anatomical unit: both breasts, both shoulder terminations, margin either side.
- The FASHN box spans the **garment**: the raw `top` mask runs `0.280 → 0.592`, which about the chest center at `0.40` is `0.12` to one side and `0.19` to the other — **asymmetric**, because the subject is leaning and the far cup is foreshortened. It is a correct bra box. It is not a chest box.

The region prompt for garment removal describes **anatomy** ("bare skin, no clothing, …"). At the denoise this use case needs, a diffusion model composes the prompted subject **to fill the masked region**, using frozen context only weakly. Hand it an asymmetric, garment-shaped region and ask for a chest, and it renders a chest scaled and centered to that region — which is precisely "one oversized breast filling the box."

This is a genuine gap in this document's design, not a tuning error, and §4.4's framing is where it entered: margins were specified to cover **boundary IoU error**, a *measurement* correction. They were never specified to perform **anatomical completion**, a *semantic* correction. Those are different jobs and no value of `margin_x` does the second one, because the required expansion is asymmetric and depends on where the body is — not on how big the garment is.

**The principle, stated for the module docstring:**

> The garment mask answers **where the garment is**. It does not answer **what region must be regenerated**. For a prompt that names anatomy, the region must bound the anatomical unit the garment sits on — otherwise the sampler renders that anatomy at the garment's scale and framing.

### 13.5 The fix, and why it is already in the vocabulary

**Derive the upper region from `{top, dress} ∪ {torso}` — the garment plus the body region it occludes — not from the garment alone.**

`torso` (FASHN class 16) is bare-skin torso. Its union with the garment is the anatomical unit, it is naturally bounded (neck above, hips below), and it is symmetric about the subject's midline by construction because it is the *body*, not the clothing. This is a change to the class set in §3.2's `ParserProfile.upper`, not a change to any margin, any clamp, or any mechanism.

It also retroactively strengthens §2.3. The `torso` class was chosen as reason 1 for FASHN-over-ATR on staged-flow grounds. It now turns out to be load-bearing for a **second, unanticipated reason** — and ATR, having no bare-skin class, could not implement this fix at all. That is a good sign about the model choice and a bad sign about relying on any parser without a body vocabulary.

**This does not generalize to the lower region, and pretending otherwise would be the same error one level down.** The analogous body class for a skirt is `legs`, which is unbounded downward — unioning it would balloon the skirt box to the feet. `derive_lower_garment_region()` therefore keeps its garment-only class set for now, and the lower/skirt case (§12 criterion 7) stays explicitly open. Do not "fix" it by symmetry.

### 13.6 Required next step: one measurement, before any code changes

**Do not change a constant or a mechanism until this is run.** It needs no GPU, no render, and no new code beyond a print statement — `class_mask()` and `mask_to_bbox()` already exist and are tested.

On the same pose3 image, dump the derived bbox for each of:

1. `{top}` alone — the shipped behavior (expect `≈ (0.2549, 0.2598, 0.3625, 0.2789)`, confirming the harness)
2. `{torso}` alone
3. `{top} ∪ {torso}` — the §13.5 candidate

and compare all three against `(0.17, 0.27, 0.46, 0.26)`.

This single measurement discriminates between every hypothesis still standing:

- **(3) lands within ±0.03** → §13.4 is confirmed, apply §13.5, re-render, done.
- **(3) improves but misses** (e.g. x0 ≈ 0.21 against a target of 0.17) → §13.4 is directionally right and the residual is a margin question. **Only then** tune `margin_x`, and tune it as a fraction of the *union's* extent, which is now an anatomical reference rather than a garment one. Record the before/after so the margin change is not credited with the class-set change's effect.
- **(3) is no better than (1)** → §13.4 is wrong, `torso` is not the unit, and the next hypothesis is that the region must be anchored on a body-scale reference (shoulder span from the parser's own classes) rather than on any mask extent. Escalate rather than tune.

The provenance log specified in §4.6 already prints the pre- and post-margin boxes, which is exactly the separation this decision tree needs — that requirement was worth its line.

### 13.7 On the `diffusers` precedent

`AutoPipelineForInpainting`'s `padding_mask_crop` is a real and well-chosen citation, and the instinct behind raising it was right. Two corrections to how it transfers, both of which matter:

1. **It is the analogue of our `crop_padding`, not of our `margin_*`.** It pads the *crop* (context the sampler sees), not the *mask* (pixels the sampler replaces). §13.2 has already excluded `crop_padding` as this failure's differentiator by measurement, so the precedent, correctly mapped, does not point at the observed bug.
2. **Its documented behavior is to find a crop region *with the same aspect ratio as the image***, because `diffusers` resizes that crop back to the full image size before inpainting. **Our canvas is 2:3 portrait.** Copying that rule here would drive every crop *toward* portrait — the opposite of §13.3's direction, and actively harmful. The rule is correct inside `diffusers`' pipeline and wrong inside ours; the difference is that we sample to `target_size`, not back to canvas size.

Cited precedent is worth more than invented design, and it was right to bring it. It just does not survive transfer in this instance, and a spec that adopted it unexamined would have shipped a regression with a citation attached.

### 13.8 Status and scope changes this amendment makes

- §12's success criterion **3 is void**. It asserted `agent/workflow_graph.py`'s diff would be one comment line. That tripwire fired correctly and, per §9.3's stated rule ("any diff means the change grew beyond its spec"), the response is to amend deliberately — which is this section. As it turns out, §13.2 excludes `workflow_graph.py` as the fix site anyway, so the file's diff **remains one comment line**. The tripwire holds after all; it simply had to be re-derived rather than assumed.
- §12's criterion **5 is failed and remains failed** until §13.6's measurement and the resulting change land.
- **Deferred, explicitly, so it is not credited with this fix:** a **floor** under `margin_*`, i.e. `max(fraction_of_mask, floor)`. Rationale for it existing at all is principled rather than hand-tuned — FASHN emits logits at ¼ of a 384×576 input, i.e. **96×144**, so one logit pixel is ~`0.0104` of image width and boundary uncertainty has a *fixed floor* of roughly 1–2 logit pixels regardless of garment size, while a pure fraction-of-mask margin tends to zero as the mask shrinks. It is **not** the cause here (this mask is ~0.31 wide, so `0.08 × 0.31 = 0.025` already exceeds that floor). Ship it separately, after §13.6, or the attribution is lost.
- The module docstring gains §13.4's principle as a new greppable **`ANATOMICAL-UNIT HAZARD`** entry alongside the eight in §5.

---

## 14. Second amendment — §13.5 disproved on x, confirmed on y; root cause is shot-scale composition

**Date:** 2026-09-16, after the §13.6 measurement and a direct read of the class overlay.

§13.5 predicted that `{top} ∪ {torso}` would recover the missing horizontal extent. **It does not.** `x0` is `0.2799` for `{top}` alone and `0.2799` for the union — bit-identical. Escalating per §13.6's own rule rather than tuning. I was wrong about the mechanism, and the overlay shows why.

### 14.1 What the overlay actually shows — two assumptions in the original bug report are false

Reading `fashn_top_torso_overlay.png` directly rather than reasoning from coordinates:

1. **The garment is not a cropped bra top.** It is a sleeveless crossover/wrap top. The original bug report's "cropped bra top" framing — which I carried forward into §1 and §13.4 — is wrong, and it is what made "the hem ends at the navel, well above the hips" sound like a *garment-length* problem.
2. **The subject is not meaningfully foreshortened on the failing side.** §13.4 attributed the garment mask's x-asymmetry about the chest centre to a leaning pose foreshortening the far cup. That is not what is happening. She is seated near-frontal with an upright torso. The asymmetry is an **arm-position** asymmetry: her image-left arm is extended down and back, planted on the ground and *away* from her body, while her image-right arm stays tucked close. That single fact explains the whole error pattern.

It also explains, precisely, why only one edge failed:

| edge | why | result |
|---|---|---|
| `x1` | right arm tucked close → garment extent ≈ body extent | passes (−0.013) |
| `x0` | left arm extended away → garment extent ≪ body extent | **fails (+0.11 raw)** |
| `y0`, `y1` | garment genuinely determines vertical extent | pass |

The coordinator's key observation is correct and is the crux: the known-good box's extra reach on `x0` goes **past her arm into background grass**, not onto more body. There was never more body to find there. `torso` could not have supplied it, and neither could any other body class.

### 14.2 The salvage: §13.5 was mis-aimed, not worthless — it fixes the **vertical**

The measurement contains a result worth extracting rather than discarding with the hypothesis:

| source | y extent | error vs known-good `(0.27, 0.53)` |
|---|---|---|
| `{top}` alone | `0.2821 → 0.5052` | `0.012`, **`0.025`** (marginal) |
| `{top} ∪ {torso}` | `0.2682 → 0.5451` | **`0.002`, `0.015`** |

The union is meaningfully better on `y` — it halves one error and cuts the other by six times, because `torso` genuinely *does* extend above the neckline and below the hem, which is exactly the anatomical-completion effect §13.4 predicted. **The prediction was right about the axis the garment occludes and wrong about the axis the arms control.** Keep the union for `y`.

### 14.3 Revised root cause: the tile must read as a *medium shot*, not a *macro shot*

The render defect — "a single anatomically-oversized breast filling almost the whole crop... as if the sampler read a tight box as extreme close-up on one feature rather than the whole chest, zoomed" — is the decisive evidence, and it is a **compositional** failure, not a coverage or resolution one.

A diffusion model has no zoom metadata. It infers subject scale **from composition**: how much of the frame the subject occupies and what surrounds it. Feed it a tile that is wall-to-wall skin and "bare chest" and "one breast in macro" are both plausible completions — nothing in frame disambiguates them. Feed it a tile containing the **body silhouette against background**, and the shot scale is pinned: the model can see how wide the person is relative to the frame, so it knows how large a breast should be.

Checked against the two boxes, this is exactly the difference:

- **Known-good** (`x 0.17→0.63`, 353×300 px, landscape): contains the torso, **both arms**, and background grass beyond the left arm. Reads as a medium shot of a seated woman.
- **FASHN-derived** (278×321 px, portrait): contains the torso and about 20 px of slack either side. No arms, no silhouette edge, no background. Reads as a macro shot of skin.

**The frame must be wider than the *body*, not merely wider than the *garment*.**

### 14.4 Where my §13.2 reasoning was insufficient — owning it

§13.2 measured frozen context at **55.5% vs 55.4%** and concluded context was excluded as the differentiator. The arithmetic is correct and the theorem (`1 − 1/(1+2p)²`, size-independent) still stands. **The conclusion drawn from it was too strong.** I measured the context ring's *area* and treated that as measuring *context*. Equal area, unequal information: the known-good ring contains arms, a silhouette edge, and background; the FASHN ring contains more skin. Area was the wrong statistic, and it let me exclude the right family of causes for the wrong reason.

What survives §13.2 unchanged: `crop_padding` as a fraction still cannot *increase* the context **ratio**, so it is not a knob that can fix this on its own. What does not survive: the claim that context content is irrelevant here. It is the cause.

### 14.5 The revised rule — split the two axes, because two different things control them

> **Vertical extent is garment-determined; horizontal extent is body-determined.**
>
> - `y` from `{top, dress} ∪ {torso}` — the anatomical unit the garment occludes. Verified to ±0.015 (§14.2).
> - `x` from the **body silhouette at the region's own y-band** — the x-extent of all non-`background` pixels within the region's rows — plus a background margin, so the frame reaches past the silhouette on both sides.

This is not a compromise between the two failed hypotheses; it is the observation that a crop top and a full dress genuinely differ in vertical extent (garment information), while shot scale is genuinely set by how wide the person is in frame (body information). One axis, one source, each for a stated reason.

The rule needs no new model, no new dependency, and no MediaPipe coupling (§3.1 holds): "all non-`background` pixels in rows `[y0, y1)`" is one `numpy` reduction over the label array we already have, using the same machinery as `mask_to_bbox()`.

**Rejected alternatives**, both suggested and both weaker:

- **Shoulder width as the scale reference.** Requires either joints (violates §3.1's zero-coupling rule) or the `torso` mask — and the measurement shows `torso` is *narrower* than the garment on the failing axis, so it cannot supply the number. Shoulder span is also an indirect proxy for the thing that actually matters, which is the silhouette-to-frame ratio.
- **Head height as the scale reference.** Available from `face`/`hair`, but doubly indirect, and it is not what the model's composition prior reads. Use the silhouette itself.

**Eyeballed from the overlay and therefore NOT to be trusted until measured** (§14.8): the body silhouette at the chest band looks to span roughly `0.20 → 0.61`, which with a background margin of ~8% of body width would give ~`(0.169, 0.645)` against a known-good `(0.17, 0.63)`. That is a suspiciously good fit and it is precisely the kind of number that must be confirmed by the dump harness rather than read off a JPEG by eye.

### 14.6 Wide mask (A) or tight mask with wide crop (B)

Two configurations satisfy §14.3:

| | mask (denoised) | crop (context) | status |
|---|---|---|---|
| **A** | body extent + margin | proportional, unchanged | **matches the known-good box, which is the one configuration with a verified clean render** |
| **B** | garment extent, tight | expanded to reach body extent + background | destroys fewer real pixels; theoretically better; **entirely unverified** |

**Ship A.** It is the configuration the human actually validated on this pose; it is bbox-only, so `agent/workflow_graph.py` keeps its one-comment-line diff and §6.1 holds; and B would change `crop_padding`'s semantics — a mechanism change — on a theory no render has tested. B is genuinely more elegant and may well be better, which is exactly why it should be adopted on evidence rather than on elegance.

**Record B with its trigger:** adopt it if denoising across the arms visibly distorts them (warped elbow, duplicated hand). That is the one cost A carries and B avoids.

### 14.7 A reversal Phase 3 should record

Phase 3's `derive_torso_region()` was built on the assumption that the region must be kept **off** the arms — that is what `x_inset = 0.15` exists to do, and its docstring says so ("the pixels just outside the shoulder/hip landmarks are arms").

**The render evidence contradicts that assumption.** The box that worked contains both arms and background beyond them; the box that failed excluded them. For a garment-removal prompt, arms in frame are what fix the shot scale. Add this to `agent/pose_regions.py`'s §3.3 docstring block — it is more useful to the next reader than the bbox numbers, because it corrects the *reasoning* that produced the original bug rather than just its output.

### 14.8 Methodology: **one known-good box cannot fix three constants**

This must be said plainly, because it is the real risk now and it applies to me. I have proposed two hypotheses fitted to a single hand-tuned rectangle; the first was disproved by measurement in one round. Any rule can be made to hit one point. §14.5 is better grounded than §13.5 — it comes from a causal account of the render defect and it reproduces the target without tuning — but it is still **one data point**.

**Before any default is locked in, a second verified pose is required.** Concretely, and in this order:

1. **Measure, don't eyeball.** On pose3, dump the non-`background` x-extent restricted to the union's y-band, and compare to `(0.17, 0.63)`. This is layer-2 work on an array that already exists — no GPU, no render. If it does not land within ±0.03 without tuning, §14.5 is wrong too; escalate again rather than introducing a fudge factor.
2. **Render pose3 with the §14.5 box** and confirm the defect is gone. One render.
3. **Take a second pose with a clearly different arm position** — ideally arms raised or both arms out — derive, render, and confirm. This is the one that tests whether the rule *generalizes* or whether it is pose3-shaped. **A rule that works on one pose is a coincidence; on two poses with different arm geometry it is a rule.**
4. Only then set `margin_*` / background-margin defaults, and record both poses' numbers in this document.

Add an **outstretched-limb guard** when implementing: a hand planted at chest height would balloon the body span. Cap the body-derived width at a multiple (start at `2.0`) of the `{top, dress} ∪ {torso}` width, and log when the cap binds. On pose3 the cap does not bind (the planted hand is below the chest band), so it is untested — say so in its docstring rather than implying it is validated.

### 14.9 Status

- §13.4 and §13.5 are **superseded** by §14.3 and §14.5 on the horizontal axis; §13.5's union is **retained for the vertical axis** (§14.2). §13.1–13.3 (the per-edge breakdown, the context-ratio theorem, the aspect-preservation correction owed to the crop-and-stitch spec) all stand.
- §12 criterion 5 remains **failed**, now with a specific, measurable next step (§14.8 item 1).
- `agent/workflow_graph.py`'s diff remains **one comment line** under Variant A.
- The `ANATOMICAL-UNIT HAZARD` docstring entry promised in §13.8 should be written as **`SHOT-SCALE HAZARD`** instead, carrying §14.3's wording — the failure is compositional, and naming it "anatomical" would preserve the hypothesis the measurement just disproved.

---

## 15. Third amendment — silhouette rule confirmed on the failing edge, restricted by body half

**Date:** 2026-09-16, after the §14.8 step-1 measurement.

| edge | silhouette-derived | known-good | error | result |
|---|---|---|---|---|
| `x0` | `0.1888` | `0.17` | **+0.019** | **passes** |
| `x1` | `0.8581` | `0.63` | +0.228 | fails |

**`x0` is the edge that was broken.** It failed by `+0.11` under every prior hypothesis — garment alone, garment ∪ torso — and the silhouette rule fixes it to within `0.019` with no tuning. §14.3's compositional account survives its first real test on the axis that was actually wrong.

`x1` fails for a reason that does not touch that account: she is leaning back on one arm with the opposite knee raised, and the raised leg crosses the chest's y-band. "Any non-`background` pixel" counts it as silhouette. The diagnosis is exactly right, and the number confirms it — the overlay puts her raised knee at roughly `x ≤ 0.86` inside the chest rows, which is `x1` to three decimals.

### 15.1 The restriction, stated as a complement rather than an allowlist

The principle, and it follows from §14.3 rather than from the numbers:

> The silhouette that sets a region's shot scale is **the body half the region belongs to**. A raised knee inside the chest's y-band is a different body part passing through; it is incidental to how zoomed-in the shot is on the chest.

Implement it as an **exclusion of the opposite half**, not as an allowlist of the same half:

| region | excluded from its silhouette | everything else counts |
|---|---|---|
| upper | `legs`, `feet`, `skirt`, `pants` | `top`, `dress`, `torso`, `arms`, `hands`, `face`, `hair`, `scarf`, `belt`, `hat`, `glasses`, `jewelry`, `bag` |
| lower | `face`, `hair`, `top`, `hat`, `glasses` | `skirt`, `pants`, `dress`, `legs`, `feet`, `belt`, `torso`, `arms`, `hands` |

**Complement, not allowlist, and the direction matters.** An unlisted or newly-added class defaults to *counting*, which errs toward a slightly wider frame. Over-inclusion widens the box a little; under-inclusion drops an arm and reintroduces the original bug outright. The two error directions are not symmetric, so the default must favour inclusion.

Two deliberate calls inside that table:

- **`hair` and `face` stay IN the upper silhouette**, against the suggestion to drop them. Hair over the shoulders genuinely is part of the upper-body silhouette and widens it about as much as the shoulders do; a face inside the chest band means the subject is bent forward, in which case it is legitimately part of that frame. Neither can intrude from a *different* body half, which is the only thing the exclusion exists to stop.
- **`bag` stays in, flagged.** A shoulder bag is compositionally part of the silhouette. A bag hanging far out to one side would widen the frame, and that is the outstretched-limb guard's job, not the class list's.

### 15.2 The outstretched-limb cap would have hidden this, and that is a lesson about guards

§14.8's cap (body width ≤ `2.0 ×` the garment-union width) is worth re-examining against this measurement. Union width is `0.3099`, so the cap is `0.620`. The unrestricted silhouette width was `0.8581 − 0.1888 = 0.669`. **The cap would have fired** and clipped the box to a plausible-looking `0.62` — hiding a `0.23` structural error behind a number that looks almost reasonable, and centring it wrongly in the process.

The cap is a **guard against absurdity, not a fix for a wrong rule.** Keep it, keep its `logger.warning` when it binds, and treat every binding as an instruction to look at the class set rather than as the system working. Had it been implemented before §14.8's measurement, this failure mode would have been considerably harder to find.

With legs excluded the cap does not bind on pose3 (predicted silhouette width ~`0.42` against a `0.62` cap), so it **remains untested** and its docstring must say so.

### 15.3 Background margin on the horizontal axis: start near zero, and do not fit it here

The silhouette extent is already very close to the known-good box before any margin is added (`0.1888` vs `0.17`). That is evidence the horizontal background margin should be **small** — roughly `0.04` of body width, not the `0.08` that §4.5 specified for garment-boundary margins, which exist to cover a different error (IoU, §13.4).

**Do not tune this number against pose3.** See §15.4.

### 15.4 Methodological stop: pose3 is now a training example, not a test

This is the third hypothesis refinement fitted to the same single hand-tuned rectangle. Each round has added a restriction that happens to repair the observed miss. **That is overfitting, and naming it is not enough — it has to change what we do next.**

The class restriction in §15.1 is adoptable because it rests on a semantic argument that would hold with no measurement at all: legs are the lower body and do not frame the chest. It is not a numeric fit. **The margin constants are a different matter** — nothing now distinguishes a principled value from one reverse-engineered out of `(0.17, 0.27, 0.46, 0.26)`.

So:

1. **Pose3's ±0.03 check no longer validates anything.** It has been fitted to three times; a pass on it now carries almost no information. It stays in the suite as a **regression** test, and it must be relabelled as one in the test docstring so nobody reads a green result as evidence the rule generalizes.
2. **A second pose, with different leg and arm geometry, is now a hard prerequisite** — not a nice-to-have, and explicitly a *held-out* test. Derive it and compare **before** touching a constant. Prefer a pose where the previous failure modes are absent (arms in, legs down) so it tests the rule rather than the patches.
3. **Only after a second pose passes un-tuned** should `margin_*` and the horizontal background margin be set, and both poses' numbers recorded here.
4. If pose 2 needs different constants than pose3, that is **not** a signal to average them. It is §11's named risk — margins becoming the new `x_inset` — arriving on schedule, and it means the rule is still wrong.

§14.8's ordering otherwise stands: measure, then render pose3 once to confirm the defect is gone, then the held-out pose.

### 15.5 Status

- §14.5's rule **survives**, with §15.1's class restriction. The failing edge is fixed; the new failure was in *which pixels count as silhouette*, not in the silhouette principle.
- §12 criterion 5 remains **failed** pending §15.4's held-out pose.
- Variant A, bbox-only, unchanged: `agent/workflow_graph.py`'s diff is still one comment line.
- The `SHOT-SCALE HAZARD` docstring entry gains §15.1's body-half rule and §15.2's note that a bound cap means "inspect the class set", never "the guard handled it".

---

## 16. Fourth amendment — held-out pose passed un-tuned; rule confirmed, constants locked at zero

**Date:** 2026-09-16, after the §15.4 held-out-pose gate.

### 16.1 The gate result

A deliberately different pose — frontal, standing, **arms tucked in**, hands clasped low, **legs down** — chosen to carry neither of pose3's failure modes. Same character and garment.

| | value |
|---|---|
| garment union `{top, dress, torso}` y-band, trimmed | `0.3682 → 0.8721` |
| restricted silhouette x (opposite half excluded), trimmed | `0.2842 → 0.7002` |
| resulting bbox | `(0.2842, 0.3682, 0.4160, 0.5039)` |
| render | **clean** — correctly-proportioned anatomy, natural transition into arms and waist, no hard seam |
| tuning applied | **none** |

**The gate passes.** This is a held-out pose, measured and rendered straight through, and the constants were not touched to make it work. Per §15.4 this is the point at which constants may be locked.

### 16.2 Tile aspect is now definitively dead — do not build aspect targeting

Running the shipped geometry on all three rendered cases puts a final number on the hypothesis §13.3 deprioritized:

| case | region aspect | tile | tile aspect | upscale | context | render |
|---|---|---|---|---|---|---|
| pose2 computed | 0.563 | 592×1024 | **0.578** | 1.17× | 55.0% | **clean** |
| pose3 known-good | 1.171 | 1024×880 | **1.164** | 1.85× | 55.4% | **clean** |
| pose3 garment-only | 0.876 | 912×1024 | **0.891** | 2.05× | 55.5% | **bad** |

**The failing case sits between the two clean ones on aspect.** A tile at `0.578` — far more portrait than the one that failed — rendered clean. Aspect is not the variable, it is not a contributing variable, and **aspect targeting must not be built.** The crop-and-stitch spec §9's tile-aspect risk entry should be annotated with this measurement so it is not re-litigated; its *stated mitigation* is still false (§13.2) but the *risk itself* is now measured as not firing in this range.

The same table retires two more candidates: **upscale factor** (1.17× clean vs 2.05× bad vs 1.85× clean — no ordering) and **context fraction** (55.0/55.4/55.5 — constant, as §13.2 proved it must be).

Across three renders, exactly one variable separates clean from bad:

> **Does the region bound the body silhouette, or only the garment?**

Clean: pose2 (silhouette), pose3 known-good (silhouette plus background). Bad: pose3 garment-only. One variable, three points, no exceptions. That is as clean a separation as this kind of investigation produces, and it is what §14.3 predicted.

### 16.3 Margins lock at **0.0** — the rule changed underneath them

Pose2's clean render used **zero margin on both axes**: the bbox *is* the measured silhouette x-extent and the measured union y-band. Checked against pose3's known-good box, zero margin also fits there:

| axis | source | pose3 computed | pose3 known-good | error |
|---|---|---|---|---|
| y | `{top, dress} ∪ {torso}` | `0.2682 → 0.5451` | `0.27 → 0.53` | `0.002`, `0.015` |
| x0 | restricted silhouette | `0.1888` | `0.17` | `0.019` |

**§4.5's margin defaults (`margin_x=0.08`, `margin_top=0.10`, `margin_bottom=0.15`) are superseded and drop to `0.0`.** This is not tuning-to-zero; it is recognising that those numbers were sized for a rule that no longer applies. They were argued in §4.4 to cover **garment-boundary IoU error** — and under §14.5 we no longer bound the garment on *either* axis:

- **x** comes from the silhouette, which is the body against background — a boundary we want to sit *at*, and one already well outside the garment.
- **y** comes from the garment ∪ `torso` union, and `torso` structurally over-covers, extending above the neckline and below the hem. The margin is built into the class set.

So under-coverage of the garment — the mechanism behind the crop-and-stitch spec's failure (2) fringe — is now prevented **by construction on both axes** rather than by a margin constant. Pose2's clean, fringe-free render at zero margin is the direct evidence.

**Keep the parameters, default them to `0.0`.** The operator escape hatch costs nothing; baking in an unvalidated non-zero number does. §11's "margins become the new `x_inset`" risk is substantially retired by this: there is no per-pose constant left to tune.

### 16.4 `trim` is mandatory on **both** measurements, and the order matters

The reported gotcha — a first pass without `trim` producing a garbage y-band from an outlier pixel near the clasped hands — is the most valuable implementation finding in this round, and it is **not** currently specified. §14.5 says "the x-extent of all non-`background` pixels" with no mention of trimming. Implemented literally, that is raw `min`/`max`, and raw `min`/`max` is exactly the trap that was hit.

Promote to a hazard, **`RAW-EXTENT HAZARD`**, and specify the pipeline order explicitly, because the two steps are dependent:

```
1. union mask   = class_mask(labels, {top, dress, torso})
2. y-band       = TRIMMED y-extent of (1)          <- trim, never min/max
3. silhouette   = non-background minus opposite-half classes,
                  restricted to rows [y0, y1) from (2)
4. x-extent     = TRIMMED x-extent of (3)          <- trim, never min/max
5. bbox         = (x from 4, y from 2), clamped, degenerate-checked
```

Step 2 must be trimmed **before** it is used to window step 3 — an untrimmed y-band pulls in rows that then admit unrelated classes into the silhouette, compounding one outlier into a wrong x-extent. Both trims use the existing `trim=0.005`.

**This vindicates a decision I nearly cut.** §4.4 chose percentile trimming over connected-component labelling on "scattered speckle" grounds, and I explicitly weighed dropping it as YAGNI. It earned its place on the first held-out pose, and it now has a second consumer. Record that in the docstring so the next reader does not simplify it away.

### 16.5 Two cheap closures before this is called done

Neither blocks locking the constants; both close the loop on pose3, which has never actually been run end-to-end under the final rule.

1. **Measure pose3's *restricted* silhouette x-extent** (free, layer-2). §15.1's class restriction was adopted on a semantic argument and confirmed only on pose2; on pose3 we have the *unrestricted* `(0.1888, 0.8581)` and a prediction of roughly `(0.19, 0.61)`. Confirm the restriction actually removes the raised leg. **If `x1` does not drop to ≈0.61, §15.1 is wrong** and pose2 passed for an unrelated reason.
2. **Render pose3 with the fully computed box** (one render, §14.8 step 2, still outstanding). Pose3's clean render used a *hand-tuned* box; the computed box has never been rendered. Until it is, pose3 is evidence about a rectangle, not about the pipeline.

### 16.6 What is now settled, and what is emphatically not

**Settled** (two poses, three renders, one measured variable):

- The rule: **y from the garment ∪ `torso` union; x from the body silhouette restricted to the region's own body half.** Both trimmed.
- Margins default `0.0` (§16.3).
- Aspect targeting: **do not build** (§16.2).
- Variant A (wide mask), bbox-only. `agent/workflow_graph.py`'s diff remains **one comment line** — §6.1 and §12 criterion 3 hold, through four amendments.

**Not settled, and not to be assumed by symmetry:**

- **`derive_lower_garment_region()` has never been measured or rendered under any of this.** Both poses tested the upper region only. The skirt/drape case — crop-and-stitch §6.3's original failure (3), still open since before this document — remains open. §15.1's lower-region exclusion list is **unvalidated**, and the lower region's whole premise is shakier: its silhouette would include `legs`, which for a draping skirt is the very thing whose extent is ambiguous. **Do not ship the lower region on the strength of the upper region's evidence.** It needs its own two poses.
- **The outstretched-limb cap is still untested.** It did not bind on either pose (pose2's union x-extent was not even recorded, so the ratio is unknown there). Ships as an unexercised guard; its docstring must say so, and §15.2's rule stands — if it ever binds, inspect the class set rather than trusting the clip.
- **The `margin_*` floor** from §13.8 is now moot at a `0.0` default. Drop it rather than carry it; reintroduce only if a real under-coverage case appears.
- **Variant B** (tight mask, wide crop) keeps its §14.6 trigger: adopt if denoising across the arms visibly distorts them. Two clean renders with arms inside the mask is meaningful evidence *against* needing it, but not proof — neither pose had a difficult arm.

### 16.7 Status

- §12 criterion **5 passes** — on the held-out pose, un-tuned. It remains **failed on pose3** pending §16.5 item 2, and pose3 stays labelled a regression test, not a validation (§15.4).
- §12 criterion **7 remains open**: the hip/skirt case is still not closed, now for the third document running. It should not be quietly deferred a fourth time — it needs its own spec amendment with its own poses, not an inherited assumption.
- §4.5's margin table and §13.8's floor are **superseded** by §16.3.
- §14.5's rule statement is **amended** by §16.4's mandatory trimming and explicit ordering.

---

## 17. Fifth amendment — STOP. The constant lock is retracted and the methodology is the problem

**Date:** 2026-09-16, after §16.5's two closures.

### 17.1 The results

**Closure 1 confirmed the prediction.** pose3's restricted silhouette came in at `0.1966 → 0.5872` against my predicted `≈(0.19, 0.61)`. §15.1's class restriction works: `x1` dropped from `0.8581` to `0.5872`, the raised leg is correctly excluded. That is a genuine prediction made in advance and met.

**Closure 2 failed, and failed differently.** The computed box `(0.1966, 0.2682, 0.3906, 0.2769)` rendered a hallucinated **second face**, tilted back, alongside the original — plus a hard rectangular edge and visible ghosting of the original head. Not the earlier "oversized single breast, wrong scale" defect. A different failure, worse than the pre-fix bug.

### 17.2 A rectangle cannot draw a face

This is the observation that reframes everything, and it should have been available to me earlier.

The prior four amendments all treated render quality as a **function of box geometry**. That model can explain *scale* errors — a frame that reads as macro instead of medium, §14.3 — because framing genuinely does drive a diffusion model's scale prior. **It cannot explain a second face.** No rectangle causes a model to draw a human head. That requires the *prompt* to license inventing a person and the *denoise* to give it room.

And look at what the geometry actually did between the two pose3 attempts:

| | x0 | x1 | width | px | aspect |
|---|---|---|---|---|---|
| garment-only (fail: oversized breast) | 0.2549 | 0.6174 | 0.3625 | 296×338 | 0.876 |
| computed silhouette (fail: second face) | 0.1966 | 0.5872 | 0.3906 | 317×336 | 0.943 |

**The box barely changed** — 21 px wider, 2 px shorter, mostly a translation left. A small geometric change produced a **categorically different** failure. That is not the signature of a geometric threshold being crossed. It is the signature of an **under-constrained, high-variance sampler** landing in a different basin.

### 17.3 The methodology has been wrong, and it is mine to own

Every render in §13–§16 was **n = 1 per configuration**, with geometry varying and seed/denoise/prompt uncontrolled and unrecorded in this document. Under that design, no render can be attributed to geometry. I have nonetheless drawn four rounds of geometric conclusions from exactly that evidence, and in §16.3 I locked constants on one clean render per pose.

The uncomfortable corollary, stated plainly: **pose2's clean render was also n = 1.** If this region is in the variance regime §17.2 describes, pose2 may have been a lucky draw, and §16's gate — which I designed and demanded — does not carry the weight I assigned it.

**§16.3's constant lock is retracted.** Margins revert to unset-and-unvalidated. §16.6's "settled" list is downgraded to "consistent with the evidence, not established by it." The one item that survives unchanged is §15.1's class restriction, because §17.1 confirmed it by a **prediction made in advance and met numerically** — the only claim in this document validated that way.

### 17.4 Do not produce a sixth geometric hypothesis

I have offered five. Three were disproved by measurement, one held on one pose and failed on another. Continuing to refine the rectangle against single renders is a random walk with a ratchet, and each round has cost real GPU time and produced a confidently-worded amendment.

**The next step is not a rule. It is three controls**, in this order, each with its decision written down *before* it runs.

**Control A — the pixel diff (free, no GPU, run first).**
Diff the failing render against its pass-1 base image and report the **bounding box of all changed pixels**. Compare it to the computed crop rect, which for this box is exactly `x 63..538, y 216..720`.
- Changed pixels **within** the crop rect → the compositor is correct; the artifact is inside the tile, so it is a **sampler** problem and geometry is exonerated.
- Changed pixels **outside** the crop rect → **mechanism bug.** `ImageCompositeMasked` writes only `destination[..., top:bottom, left:right]`, so any change beyond that rect means the mask or the composite coordinates are wrong — and **every geometric conclusion in §13–§16 is contaminated**, because we would have been reading compositor misbehaviour as evidence about box geometry.

The ghosting of the original head makes this genuinely uncertain rather than a formality. Ghosting is `mask * source + (1 - mask) * destination` at intermediate mask values — the signature of a mask that is partially-on where it should be zero. It is at least as consistent with a mask-geometry fault as with a sampler hallucination. **I am not calling it from eyeballed pixel coordinates off a rendered image** — that is exactly the error §14.5 warned about, and I am not going to commit it twice.

**Control B — the same-box, same-seed re-render of the known-good rectangle (1 render).**
Re-render pose3 with the **hand-tuned known-good box**, at the **same seed, denoise, and region prompt** as the §17.1 failure.
- Clean → geometry is a real variable and the computed box is genuinely worse; resume, but only under §17.5's protocol.
- **Also fails** → geometry was never the differentiator. Something else changed between the original clean render and now (prompt, denoise, LoRA strength, base image), and §13–§16's entire evidence base is invalid. This is the single highest-information render available and it costs one job.

**Control C — seed variance at fixed geometry (3 renders).**
The computed box, three different seeds.
- 3/3 fail → the failure is deterministic and geometric, and single renders are informative.
- 1–2 of 3 clean → **single renders cannot validate a geometric rule at all**, and every conclusion in this document — including pose2's pass — needs re-establishing at n ≥ 3.

### 17.5 What must be recorded from now on, and was not

No render in this document has its **seed, denoise, region prompt, LoRA strengths, or base image** written down. That is why nothing can be re-attributed now, and it is the root cause of §17.3.

From here, every render reported against this spec carries those five values. The sidecar already captures them (crop-and-stitch §8.3) — they simply have to be quoted in the report rather than left in the file.

### 17.6 A structural limitation worth naming regardless of how the controls land

The region sampler **has no working negative prompt**. `KSampler.cfg` is hardcoded to `1.0` for Flux's guidance-distilled sampling, which makes node `40` inert — this is documented and correct in the crop-and-stitch spec §4.5, but its consequence has not been stated: there is **no lever that says "no additional people"**. The only controls over region content are the positive prompt and `denoise`.

So if Control A exonerates the compositor, the levers are, in order of expected effect: **lower `denoise`**; a region prompt that describes *surface and anatomy in place* rather than naming a person (a prompt containing "woman" invites a whole woman, head included); and only then geometry.

That is a genuinely different investigation from this document's, and if the controls point there it should get its own spec rather than a sixth amendment here.

### 17.7 Status

- **All constants unlocked.** §16.3 retracted. §16.6's "settled" list downgraded.
- **Surviving unchanged:** §15.1's body-half class restriction — confirmed by advance prediction (§17.1); §13.2's context-ratio theorem; §16.2's retirement of tile aspect, upscale, and context fraction (three renders, no ordering).
- **Now in doubt:** everything that rested on n = 1 renders, including §16's held-out gate.
- §12 criteria **5 and 7 both fail.** Criterion 7 (the hip/skirt case) has never been touched and must not be inherited (§16.6).
- `agent/workflow_graph.py` still has a one-comment-line diff — **and Control A exists partly to check whether that file deserved to stay untouched.**

---

## 18. ROOT CAUSE — canvas-size mismatch in the staged flow. All pose3 render evidence is void.

**Date:** 2026-09-16, from the Control A result plus the per-render sidecars.

Control A was the right call and it found the bug. It is **not** the compositor, and it is **not** sampler variance. It is a **canvas-size mismatch**, and it invalidates every render-based conclusion drawn about pose3 across §13–§17.

### 18.1 The evidence, in four numbers

The sidecars record `width: 1024, height: 1024` for every render in this investigation. **Every geometry calculation in §13–§17 — mine and the review loop's — used 768 × 1152.** Recomputing pose3's grown rect at the size the pipeline actually used:

| | x | y |
|---|---|---|
| geometry **as the pipeline computed it** (`spec.width/height` = 1024×1024) | `193 .. 610` | `266 .. 567` |
| **measured changed pixels** (Control A) | `197 .. 601` | `271 .. 559` |
| geometry **as intended** (the base image's real size, 768×1152) | `142 .. 459` | `300 .. 636` |

**The measured changed-pixel box sits exactly inside the pipeline's computed rect**, inset 4–9 px on every edge — precisely the `feather = 16` ramp falling below the diff's threshold of 15. There is no leak. **The compositor wrote exactly where it was told**; the rect it was told was computed against the wrong canvas.

Control A's apparent 63 px "overshoot" was an artifact of comparing the measurement against a crop rect computed at 768×1152. The same mix-up explains the `11.5%` figure: `101,751 / (768 × 1152) = 11.5%`, but `101,751 / (1024 × 1024) = 9.7%`, which matches the mask rect's area once feather is accounted for. **The check was sound; only the reference number was wrong**, and it still surfaced the bug.

### 18.2 The mechanism

```
pose3 base image  768 × 1152     spec.width/height  1024 × 1024   -> MISMATCH
pose2 base image 1024 × 1024     spec.width/height  1024 × 1024   -> match
```

In the staged two-pass flow, `apply_base_image()` rewires node `9` to the `LoadImage` at `220`, and the base chain is **pruned** — `EmptySD3LatentImage` (node `27`) never executes. So in a pass-2 job `spec.width`/`spec.height` describe a latent that is never created; the pixels flowing through `ImageCrop` are **the loaded PNG's**, at the PNG's own dimensions.

But `FluxBackend.generate()` passes `spec.width`/`spec.height` into `apply_detail_regions()`. Those values parameterize every clamp in `_region_rect()` and `_region_crop_geometry()`. So the entire crop/mask/tile geometry is computed for a 1024×1024 canvas and then applied to a 768×1152 image.

The crop-and-stitch spec anticipated *a* version of this — "`width`/`height` must be the same values `patch_scalars()` writes to node `27`... A mismatch produces a crop/mask geometry computed against the wrong canvas size" — but it only guarded `spec` **against node 27**. It never considered that in the staged flow **neither of those is the canvas**; the uploaded file is. The ordering contract between `apply_base_image()` and `apply_detail_regions()` was written and tested; the *dimension* contract between them was never stated.

### 18.3 This explains every result, including the ones that looked like successes

- **pose2 rendered clean because its base image is 1024×1024 and there was no mismatch.** Its geometry was correct. It is the only render in this document whose bbox meant what it said.
- **Every pose3 render failed because its geometry was wrong** — shifted right and up, and much wider. The applied region's top edge landed at `y = 266` instead of `300`, which on the real image is up in her jaw and neck. **That is where the second face came from**: the mask covered part of her actual face. Not a hallucination out of nowhere — the sampler was asked to regenerate a region that genuinely contained a chin.
- **The "known-good" hand-tuned rectangle is not known-good.** It was tuned by a human watching outputs *through this broken transform* — widened until the render looked right. Its normalized numbers are **compensating for the bug**. At 1024² it lands at `x 166..653, y 268..551`; at the true size it would be `x 122..492, y 303..619`. This is exactly backwards from how it has been used for five amendments: a correct normalized box (segmentation-derived) rendered badly, while an incorrect one (hand-tuned against the broken path) rendered well. **The acceptance target `(0.17, 0.27, 0.46, 0.26)` in §1, §4.5, and §9 is not a ground truth and must be retired.**

### 18.4 What is void, and what survives

**Void — every render-based conclusion involving pose3:**

- §14.3's shot-scale account. Its entire evidence was pose3's garment-only failure versus pose3's hand-tuned success, **both through the broken transform**. It may still be true; it is currently unevidenced.
- §16.2's retirement of tile aspect, upscale, and context fraction. The table mixed pose2 computed at 768×1152 (its real size is 1024×1024) with pose3 at a size the pipeline did not use. **Every number in it is wrong.** Aspect is *un-retired* — not revived, just back to unknown.
- §16.3's margin lock (already retracted in §17.3) and §16's held-out gate.
- §17.2's "a rectangle cannot draw a face." Correct as stated, and it is what forced Control A — but the premise that the box was where we thought was false, so its conclusion about sampler variance does not follow.

**Survives, because none of it depends on a render:**

- **§15.1's body-half class restriction** — confirmed by numeric prediction made in advance (§17.1), on the label array, no pipeline involved.
- **§13.2's context-ratio theorem** `1 − 1/(1+2p)²` — algebraic.
- **§16.4's mandatory trimming** and its ordering — found by measurement on the array.
- **§2's model selection** and **§5's hazards** — no renders involved.
- The `DRESS-AMBIGUITY` guard's correct refusal of the ATR profile.

### 18.5 The fix

**One canvas, resolved once, in the layer that already does I/O.**

`agent/workflow_graph.py` must stay I/O-free, so it cannot read image dimensions — it is correct as written and its one-comment-line diff **still stands**. The bug is in the caller.

1. **`agent/image.py`, `FluxBackend.generate()`** — resolve the canvas exactly once, before any graph mutation:
   ```
   canvas_w, canvas_h = (base image's actual size) if base_image else (spec.width, spec.height)
   ```
   and pass `canvas_w`/`canvas_h` to `apply_detail_regions()`. It already opens/uploads the base image, so this is I/O it is already doing.
2. **Warn loudly on mismatch.** When a base image is present and its size differs from `spec.width`/`spec.height`, `logger.warning` with both sizes and the note that `spec.width/height` are inert in a pass-2 job. Silence is what let this run for five amendments.
3. **`apply_detail_regions()` docstring** — replace "must match `spec.width`/`spec.height`" with: *must be the dimensions of the image that will actually flow into node `9`'s `images` input — in the staged flow that is the **base image's** size, not `spec.width`/`spec.height`.* Add a greppable **`STAGED-CANVAS HAZARD`** to the module docstring's `220-229` block, beside the existing ordering contract.
4. **Test** (`tests/test_image.py`, no GPU): a staged job whose `base_image` is 768×1152 while `spec.width/height` is 1024×1024 must inject an `ImageCrop` whose rect lies within **768×1152**. That test fails today and is the regression pin.

This is backend-dev's to implement — it is `agent/image.py` wiring plus a test, and §18.6 is the re-test plan, not more design.

### 18.6 Re-test plan — and do not redesign anything first

**No new geometric hypothesis. No margin tuning. No aspect targeting.** The rule as it stands (§14.5 + §15.1 + §16.4) has never actually been tested; run it before changing it.

1. Fix §18.5. Confirm by test, not by render.
2. **Re-render pose3 with the computed silhouette box** `(0.1966, 0.2682, 0.3906, 0.2769)` on the fixed pipeline, same seed `123455`, same denoise `0.85`, same prompt. This is the first honest test of the rule on this pose.
3. **Re-render pose2** unchanged, to confirm the fix does not regress the one render that was already correct (its canvas matched, so it must be byte-comparable).
4. Only then judge the rule — and judge it at **n ≥ 3 seeds**, per §17.4's Control C, which is still the right instrument.
5. **Re-derive an acceptance target.** §1's `(0.17, 0.27, 0.46, 0.26)` is retired (§18.3). A new one has to come from a render that is clean on a pipeline whose geometry is correct.

Controls B and C are **suspended**, not cancelled. Both were designed to separate geometry from sampling variance; with a known geometry bug in the path, neither can answer that question yet. Re-run C after step 2.

### 18.7 The process lesson, recorded because it is the expensive one

Five amendments, three disproved hypotheses, and several paid renders were spent diagnosing box geometry while the pipeline was applying a different box than the one specified. Two things would each have caught it on day one:

- **§17.5's rule, one round too late.** Seed, denoise, prompt, base image — and **canvas dimensions** — should have been quoted in the first render report. The sidecar had `width: 1024, height: 1024` in it the entire time; nobody read it, including me. **Add canvas dimensions and base-image dimensions to that mandatory list.**
- **Verifying the frame before interpreting the picture.** I computed tile geometry in §13.2 and §16.2 to four significant figures on an assumed canvas size I never checked, and presented the results as measurements. They were arithmetic on a guess. The check — one `Image.open().size` — costs nothing and would have invalidated the assumption immediately.

The single most useful habit available here: **before reasoning about any render, confirm the dimensions of the image it was actually computed against.**

---

## 19. Validation on a correct pipeline — upper region locked, with one open YAGNI question

**Date:** 2026-09-16, after the §18.5 fix (commit `9462b9c`) and the §18.6 re-test.

### 19.1 Result

| pose | canvas (from sidecar) | bbox | seed | result |
|---|---|---|---|---|
| pose3 (seated, leaning, arm out, knee up) | 768×1152 | `(0.1966, 0.2682, 0.3906, 0.2769)` | 123455 | **clean** |
| pose2 (standing, frontal, arms in, legs down) | 1024×1024 | `(0.2842, 0.3682, 0.4160, 0.5039)` | 998877 | **clean** |

Both verified from the sidecars rather than the report: the new `canvas_width`/`canvas_height` fields record `768×1152` and `1024×1024`, distinct from the inert `spec` `1024×1024`, and the output PNG dimensions match. The mismatch warning fired on pose3 and not on pose2, exactly as §18.5 specified. **The fix is confirmed in the data, not only in the log.**

**The same box that produced the hallucinated second face now renders correctly, unchanged.** That is as clean a confirmation of §18's root cause as exists — one variable changed, catastrophic failure became clean output, box identical.

### 19.2 Locked for the upper region

On real evidence for the first time in this document: **two genuinely different poses** (opposite arm and leg geometry, different canvas sizes, different seeds), **one untuned rule**, both clean.

```
y-band  = TRIMMED y-extent of class_mask({top, dress, torso})
x-extent= TRIMMED x-extent of (non-background MINUS opposite-body-half classes)
          restricted to rows [y0, y1) from the y-band
margins = 0.0 on both axes
profile = FASHN_PROFILE;  trim=0.005, min_coverage=0.005, min_extent=0.02
```

with §16.4's ordering (trim the y-band **before** it windows the silhouette) and §15.1's body-half complement. **Locked.** The two boxes above become the regression fixtures, replacing §1's retired `(0.17, 0.27, 0.46, 0.26)`.

`agent/workflow_graph.py`'s diff remains one comment line; the canvas fix landed in `agent/image.py`, which is where §18.5 put it.

### 19.3 The one thing I want tested before shipping the complexity — and it is one render

**We do not know that the silhouette rule is necessary.**

§14.3's shot-scale account is what motivated it, and §18.4 voided that account's entire evidence base — both supporting renders went through the broken canvas path. So the rule works, and its rationale is currently unevidenced. Those are different things and the difference is worth one job.

The specific untested possibility: **the original garment-only box may render clean on the fixed pipeline.** Its failure — "oversized single breast" — was also through the broken path. It has never been tried on a correct one.

> **Run pose3 with the original garment-only box `(0.2549, 0.2598, 0.3625, 0.2789)`, seed `123455`, denoise `0.85`, same prompt, on the fixed pipeline.**

The outcomes are not symmetric, and one of them is worth a great deal:

- **Renders clean** → the silhouette machinery is unnecessary. Delete the silhouette function, the body-half complement tables, and the raised-leg failure mode that only exists because of it. Derivation collapses to "trimmed bbox of the garment class union" — which is roughly where §4.4 started, with the canvas bug as the real culprit all along.
- **Fails** → the silhouette rule is doing real work, its rationale is re-evidenced, and it ships justified.

**This also unblocks the lower region, which is the part that matters most.** The skirt/drape case has now been deferred across four documents. Its main blocker is that §15.1's lower-region class list is unvalidated and conceptually shaky — the lower silhouette would include `legs`, whose extent is exactly what is ambiguous for a draping skirt. **If garment-only suffices, the lower region needs no body-half logic at all and ships immediately with no new design.** One render could close a four-document deferral.

This is a YAGNI test, not more validation of a working thing. I would not ship the silhouette complexity without it.

### 19.4 Seed variance: characterize, do not gate

§17.4's Control C required n ≥ 3 seeds. The evidence that motivated it — "two similar boxes, categorically different failures" — is now explained deterministically by §18, so the high-variance hypothesis has lost its supporting evidence. It was never disproved, only never measured.

**Downgrade it from a gate to a characterization.** Run 3 seeds per pose alongside §19.3's test. The result does not change whether the rule locks; it tells the operator whether to expect an occasional reroll, which is genuinely useful and currently unknown. Do not hold the lock on it.

### 19.5 Still open, and still not to be assumed

- **The lower/skirt region is untested.** §12 criterion 7, open since before this document. It must not ship on the upper region's evidence. §19.3 is the cheapest path to unblocking it.
- **Why the rule works is unknown.** §14.3 is a plausible story with no surviving evidence. Record it as a hypothesis, not a finding, in the `SHOT-SCALE HAZARD` docstring — and pending §19.3, the honest phrasing is *"a garment-only box failed once, on a pipeline we later found to be broken."*
- **Tile aspect remains un-retired** (§18.4 voided §16.2's table). Two clean renders at different aspects are consistent with it not mattering but cannot retire it without a failure to compare against. §19.3 supplies exactly that comparison point if it fails.
- **The outstretched-limb cap has never bound.** Ships unexercised; docstring must say so.
- **Variant B's trigger** (§14.6) has not fired: two clean renders with arms inside the mask is now real evidence against needing it.

### 19.6 What actually went right

Worth recording beside §18.7's lesson, because the same loop that burned five amendments is what caught the bug.

Control A was specified with its decision rule written **before** it ran, and it was free. It returned a result that pointed at the wrong culprit — and the discipline of checking the reference number rather than acting on the conclusion is what turned it into the root cause. The finding survived; only the attribution changed.

The general form: **a cheap check with a pre-committed decision rule is worth running even when you expect to know the answer, and its conclusion is worth re-deriving before you act on it.**

---

## 20. FINAL — the original §4.5 derivation was correct. Delete §13–§19's design output.

**Date:** 2026-09-16, after the YAGNI test and the 3-seed variance check.

### 20.1 What was actually validated — and it is not what I proposed

The garment-only box tested 4/4 clean is `(0.2549, 0.2598, 0.3625, 0.2789)`. Reconstructing it from §17.1's raw trimmed masks:

```
{top} raw trimmed:  x 0.2799..0.5924  (w 0.3125)   y 0.2821..0.5052  (h 0.2231)
apply margin_x=0.08, margin_top=0.10, margin_bottom=0.15   ->   (0.2549, 0.2598, 0.3625, 0.2789)
                                                      TESTED ->   (0.2549, 0.2598, 0.3625, 0.2789)   EXACT
```

**That is §4.5 exactly as originally specified and as backend-dev originally implemented it** — `{top, dress}` classes, margins `0.08 / 0.10 / 0.15`. It is *not* the `{top, dress, torso}` union with zero margins I proposed in §16.3; that is a different, narrower, **untested** box `(0.2799, 0.2682, 0.3099, 0.2769)`.

### 20.2 The conclusion, stated without softening

**The original implementation was correct all along.** It "failed" an acceptance target — `(0.17, 0.27, 0.46, 0.26)` — that was itself hand-tuned through the canvas bug (§18.3), so the target was wrong, not the derivation.

**Everything designed in §13 through §19 was chasing a bug in `agent/image.py`.** Five hypotheses, three disproved, several paid renders, and a great deal of confidently-worded architecture — none of it was needed. The spec through §12 was right.

Retracted accordingly: **§19.2's lock** (it locked the wrong rule), **§16.3's zero-margin lock**, and §14.5/§15.1's rule in its entirety as a *shipping* decision.

### 20.3 Delete

**Remove:** the silhouette function, the body-half complement tables (§15.1), the y-band-windowing order (§16.4 — the windowing, not the trimming), the union-for-y, zero margins, the outstretched-limb cap, and the `SHOT-SCALE HAZARD` docstring block.

**Restore/keep:** §4.5's derivation and margins, unchanged; `class_ids_for()`, `class_mask()`, `mask_to_bbox()`; **percentile trimming** (§4.4 — independently vindicated by the untrimmed-outlier incident in §16.4 and load-bearing in the validated box); the `DRESS-AMBIGUITY` guard (it correctly refused ATR); §2's model selection; §5's hazards; §18.5's canvas fix and its `STAGED-CANVAS HAZARD`.

**Delete it rather than keep it for the lower region.** Keeping unused machinery against a speculative future need is the anti-pattern this document has already paid for once. It is in git history; recovering it is a revert. And §20.5 makes it moot.

### 20.4 Two loose ends, one render each — do not skip the first

1. **pose2 with the §4.5 derivation.** Garment-only is validated on **pose3 only** (4 seeds). pose2 has only ever been rendered with the silhouette box. Every rule in this document has been held to a two-pose bar and this one must be too — including now, when the answer is the one I want. **Run it before deleting anything.**
2. **The seed-777 faint vertical line.** Not noise, and not a class-set signal — a **feather** setting that was never followed. `DetailRegionSpec.feather` defaults to `16`, but `agent/models.py`'s own recommendation table says garment removal wants **24–48**. Every render in this investigation used the default. Re-run seed 777 at `feather=32`; if the line goes, that is the documented lever working and the default should be revisited for this use case. One faint edge in four seeds at a below-recommended feather is the expected symptom, not a defect.

### 20.5 The lower/skirt region is now unblocked, and it is symmetric

This was the stated motivation for keeping the complex machinery, and the YAGNI result removes it. With garment-only sufficient, the lower region needs **no body-half logic, no silhouette, no new design**:

```
derive_lower_garment_region()  ->  classes {skirt, pants, dress}, §4.5 margins
```

`margin_bottom` is the one number to watch — §4.5 argued `0.20` there because a draping hem is the softest boundary the parser sees, and that is exactly crop-and-stitch §6.3's original failure (3). Test it on two poses with different drape, same as everything else.

**Open since before this document and now finally actionable.** It should be the next thing done, not deferred a fifth time.

### 20.6 Closing assessment

Net outcome: **one real bug found and fixed** (`agent/image.py`'s staged-flow canvas mismatch, commit `9462b9c`), **one real hazard documented** (`STAGED-CANVAS`), and the original design validated at 4/4 across seeds.

The cost was five amendments of architecture that had to be deleted. The cause was diagnosing renders without verifying the canvas they were computed against — a single `Image.open().size`, available from the first sidecar. §17.5's recording rule and §18.7's habit exist so this is a one-time cost.

The one thing that worked throughout: **every hypothesis was written down with a falsifiable prediction and a pre-committed decision rule, and every one that failed was recorded as failed rather than quietly amended.** That is what made it possible to delete five rounds of work in a single section instead of carrying it forward as unexplained complexity.

---

## 21. §20 IS RETRACTED — the silhouette rule ships. pose3 was never a discriminating test.

**Date:** 2026-09-17.

§20.4 required pose2 with the shipped §4.5 derivation **before any deletion**. It was run. **It fails.** §20's conclusion was wrong and the deletion must not happen.

### 21.1 The result, and why it is the strongest evidence in this document

| pose | §4.5 derivation | silhouette rule |
|---|---|---|
| pose3 | **clean** (4 seeds) | **clean** |
| pose2 | **FAILS** — oversized chest, arms compressed beneath it | **clean** |

**pose2's evidence was never contaminated.** Its base image is 1024×1024 and its `spec` is 1024×1024, so the §18 canvas mismatch never applied to it — confirmed by the mismatch warning not firing on either of its renders. Both pose2 results are geometrically sound, before and after the fix.

That makes this the **cleanest controlled experiment in the entire investigation**: same pose, same base image, same canvas, same seed regime, same prompt, same mechanism — **one variable, the box width** — and opposite outcomes.

And the failure mode is the diagnostic one: *oversized chest, arms compressed unnaturally close beneath it.* That is §14.3's shot-scale signature, on a pose where nothing else can explain it.

### 21.2 pose3 could not have answered this, and that was computable in advance

| pose | §4.5 width | silhouette width | separation |
|---|---|---|---|
| pose3 | 0.3625 | 0.3906 | **7.8%** |
| pose2 | 0.3240 | 0.4160 | **28.4%** |

On pose3 the two rules produce nearly the same rectangle — they differ by 8% of width, well inside the range where both land on the same body. Four clean seeds there say only that *pose3 does not distinguish the rules.* I read "4/4 clean" as "garment-only is sufficient" when it actually meant "this test has no discriminating power."

**This was computable before running a single render.** Both boxes were already in this document; dividing one width by the other takes seconds. I ran a YAGNI test on the one pose that could not answer it, and then wrote a confident deletion order on the result.

### 21.3 The design, restored and now properly evidenced

**Ship the silhouette rule.** §19.2's lock is reinstated verbatim; §20.2's retractions are themselves retracted.

```
y-band   = TRIMMED y-extent of class_mask({top, dress, torso})
x-extent = TRIMMED x-extent of (non-background MINUS opposite-body-half classes)
           restricted to rows [y0, y1) from the y-band
margins  = 0.0 both axes;  FASHN;  trim/min_coverage 0.005, min_extent 0.02
```

Scoreboard on the fixed pipeline, uncontaminated: **silhouette 2/2 poses clean; §4.5 1/2.**

**§20.3's deletion list is cancelled in full.** The silhouette function, the body-half complement tables (§15.1), the y-band windowing order (§16.4), the union-for-y, and zero margins all stay. The `SHOT-SCALE HAZARD` block stays and should now be written as a **finding** rather than a hypothesis — §21.1 is the evidence §18.4 had voided, re-established on a pose the bug never touched.

Retained from §20 regardless, because these were never contingent on the deletion: §18.5's canvas fix and `STAGED-CANVAS HAZARD`; percentile trimming; the `DRESS-AMBIGUITY` guard; §2's model selection; §5's hazards.

### 21.4 Consequences to state plainly

- **§20.5's "lower region unblocked" is retracted.** It was contingent on garment-only being sufficient. The lower region needs the body-half silhouette after all, and its class list remains **unvalidated** — with `legs` inclusion still conceptually unresolved for a draping skirt. Re-blocked, and it needs its own two poses, chosen to *separate* whatever rules are in contention (§21.2's lesson applies there first).
- **Seed variance is now the real gap.** §4.5 has 4 seeds on pose3; the silhouette rule has **one seed per pose**. Run 3 seeds × 2 poses on the silhouette rule. This is no longer optional characterization — it is the shipping rule and it has the thinner seed coverage of the two.
- **The seed-777 feather finding (§20.4 item 2) stands** and is independent: `feather` defaulted to `16` against `agent/models.py`'s own documented `24–48` for garment removal. Worth fixing regardless of which rule ships.

### 21.5 The lesson, which is mine and is not the same as §18.7's

§18.7's lesson was about verifying the frame before interpreting the picture. This one is different and I committed it after writing that one:

> **Before concluding that two designs are equivalent, check whether the experiment could have told them apart.**

A test that cannot distinguish the hypotheses returns "no difference" no matter which is true, and 4/4 clean feels like strong evidence while carrying almost none. The check is arithmetic on numbers already in hand — compute the separation between the candidate outputs *first*, and if it is small, that pose is a regression fixture, not an experiment.

Applied going forward: **every future comparison in this document must state its separation statistic before it runs.** For the lower region, that means picking poses where the competing rules visibly disagree, not poses that are convenient.

The process held, which is the one genuinely good thing here: §20.4 demanded this render *before* deletion, specifically because the answer was the one I wanted. That gate is the only reason five rounds of correct work were not deleted on a bad conclusion.

---

## 22. Arms-raised pose — a third candidate rule, and a failure that may not be geometry at all

**Date:** 2026-09-17.

New real render, fixed pipeline, no canvas confound: arms straight overhead. Shipped garment-only bbox `(0.3993, 0.4612, 0.2991, 0.2649)` → **failed**. Label distribution: `top` **3.2%** of frame, `torso` **7.5%** — the raised-arm angle exposes much bare skin and little fabric, so the box is built from a 3.2% signal.

### 22.1 The tally is not apples-to-apples, and the failure is two failures

**Coverage, stated precisely:** garment-only has been rendered on 4 poses (2 clean, 2 failed). The silhouette rule has been rendered on **2** — and **not on this one**. So this is evidence *against* garment-only; it is **not** evidence *for* the silhouette rule here. Per §21.5, an untested comparison has no separation statistic and therefore no verdict.

More importantly, **two distinguishable failures are being reported as one**, and they have different owners:

| observed | plausible cause | owner |
|---|---|---|
| (a) garment not removed; **a sheer lace top appeared** | the model regenerated clothing *inside* the mask — prompt/prior/denoise | **not geometry** |
| (b) hand/torso distortion near the chest | framing / shot-scale | possibly geometry |

**(a) is almost certainly not a bbox problem.** A garment surviving *outside* the mask is a coverage failure; a *new* sheer lace top appearing *inside* it is the model's prior overriding "no clothing whatsoever" at `denoise=0.85`. The crop-and-stitch spec predicted exactly this and assigned it elsewhere: if removal fails at adequate resolution, *"the model prior, not the mask, is the obstacle — and the next lever is a content LoRA or an inpaint-specialized checkpoint, which is a different spec."*

**Do not let the derivation question absorb (a).** Tuning rectangles to fix a prompt/prior problem is the error class this document has already committed twice. Cheap discriminator, no geometry change: re-run the **same box** at `denoise=0.95`, and again with a region prompt carrying no garment-adjacent nouns. If the lace disappears, (a) is content and leaves the geometry tally entirely.

### 22.2 The silhouette rule may degenerate on this pose — a structural limitation worth knowing before testing it

The silhouette rule widens a region by picking up **arms and hands inside the region's y-band**. With both arms raised overhead, the arms have *left* the chest band. At chest height the silhouette may be little more than the torso itself — in which case **the silhouette box ≈ the garment box and the rule adds nothing here.**

That is a genuine limitation of §14.5, not a reason to doubt it on pose2 (where it is measured and clean). It predicts that this pose has **low separation** between the rules — which, if true, makes it another non-discriminating test, exactly like pose3 in §21.2. **Measure the separation before rendering.**

### 22.3 A third candidate, which the 3.2%/7.5% diagnostic points at directly

The reported diagnostic — garment-only ignores `torso`, which carries more than twice the signal here — suggests a **minimal** change to the shipped rule rather than the full silhouette machinery:

| | rule | poses rendered | result |
|---|---|---|---|
| **A** | `{top, dress}` + margins `0.08/0.10/0.15` (shipped) | 4 | 2 clean, 2 fail |
| **B** | `{top, dress, torso}` + the same margins — **both axes** | **0** | untested |
| **C** | silhouette rule (§14.5 + §15.1, zero margins) | 2 | 2 clean |

**B has never been tested and is meaningfully simpler than C**: no body-half complement tables, no y-band windowing, no silhouette pass — one extra class in one set. If B is sufficient, C's machinery goes and the lower region unblocks again (§20.5's hoped-for outcome, via a different route).

Note that C already uses `{top, dress, torso}` for its y-band, so on the y axis **B and C agree by construction**. They differ only on x — which means the A→B→C progression is cleanly separable rather than three arbitrary options.

### 22.4 The next step is free, and it is not a render

We now have label data for **four** poses. Measuring all three rules on all four is pure layer-2 arithmetic — no GPU, no pod, minutes.

1. **Compute A, B, and C boxes for all four poses.** Report them as a table.
2. **Compute the separation statistic** (width ratio, per §21.2) for A↔B, B↔C, A↔C on each pose.
3. **Render only where the rules actually disagree**, prioritising the two poses where A failed — those are where B and C have to earn their keep.
4. Where separation is small, record the pose as a **regression fixture**, not an experiment. That is the §21.5 rule, applied prospectively for the first time.

This ordering answers the open question at roughly one-quarter the render cost of testing rules pose-by-pose, and it will say in advance whether the arms-raised pose can discriminate at all (§22.2).

### 22.5 Shipping position, unchanged for now

**C remains the shipping rule** — it is the only one with no failures (2/2). But its coverage is thin and now demonstrably thinner than A's, and §22.2 identifies a pose class where it may not help. **This is not a settled design**; it is the best-supported of three candidates, two of which are under-measured.

No change to the implementation until §22.4's table exists. Nothing here is a reason to write code today.

---

## 23. A-vs-B separation table (persona_2, 10 poses) — decision rule pre-committed

**Date:** 2026-09-17. Free layer-2 analysis, second character. Rule **A** = `{top, dress}` + margins; rule **B** = `{top, dress, torso}` + same margins.

| pose | A width | B width | separation | class |
|---|---|---|---|---|
| base_03 | 0.2186 | 0.3614 | **39.5%** | discriminating |
| base_09 | 0.3693 | 0.4520 | **18.3%** | discriminating |
| base_01 | 0.4577 | 0.5505 | **16.9%** | discriminating |
| base_02 | 0.4429 | 0.4962 | 10.7% | marginal |
| base_07 | 0.2843 | 0.2979 | 4.6% | non-discriminating |
| base_08 | 0.3421 | 0.3353 | 2.0% | non-discriminating |
| base_06 | 0.3376 | 0.3342 | 1.0% | non-discriminating |
| base_05 | 0.3285 | 0.3262 | 0.7% | non-discriminating |
| base_04 | 0.4531 | 0.4554 | 0.5% | non-discriminating |
| base_00 | 0.2957 | 0.2957 | 0.0% | non-discriminating |

**The distribution is bimodal** — five poses at ≤2%, three at 17–40%. B is therefore not a systematic widening of A; it is a targeted correction that fires only where `torso` carries signal `top` does not. That is a meaningful structural result on its own: whatever B buys, it buys on a *minority* of poses, and the shipped rule A is already equivalent on half of them.

### 23.1 Unexpected finding: the derivation is **non-monotonic** under class addition

On base_05, base_06 and base_08, **B is NARROWER than A** (`0.3262 < 0.3285`, `0.3342 < 0.3376`, `0.3353 < 0.3421`). Adding a class to a union cannot shrink the mask, so this is the **percentile trim**: `trim=0.005` is a fraction of *total mask pixels*, so adding `torso` raises the pixel count and moves the trim threshold, cutting further into the tails.

The magnitude is small (0.7–2.0%) and not a defect. But it is surprising behavior that will confuse someone eventually, and it means **"add a class to widen the box" is not a reliable intuition.** Record it as a greppable **`TRIM-NON-MONOTONIC HAZARD`** in the module docstring. It is also a second, independent reason the separation table had to be computed rather than assumed.

### 23.2 Correction: the skipped poses are **undetermined**, not regression fixtures

Logging base_00/04/05/06/08 as "regression fixtures" would record an assumption as a baseline. **A regression fixture requires a known-good render, and these have never been rendered by either rule.** All the math establishes is that *A and B agree there* — not that either is correct. Both could fail identically.

Label them **"non-discriminating (A≡B), outcome undetermined."** Correct to skip them for the A-vs-B question; wrong to bank them as passes. This is precisely how `(0.17, 0.27, 0.46, 0.26)` became a false ground truth for five amendments — a number that was never validated getting treated as one because it was written down.

### 23.3 Decision rule, committed before the renders

Per §21.5, written down in advance so the result cannot be rationalised after the fact. Across the three discriminating poses:

| outcome | conclusion | action |
|---|---|---|
| B clean where A fails, on all 3 | **B > A.** The `torso` class is the load-bearing fix | ship B; C must now justify its extra machinery on poses B fails |
| A and B **both clean** on all 3 | separation does not predict outcome — **the width hypothesis weakens badly** | stop widening; re-examine §14.3 and look at denoise/prompt (§22.1) |
| A and B **both fail** on some pose | neither garment-class rule suffices there | that pose is the one to test **C** on next session |
| B fails where A is clean | B is worse; `torso` adds noise | revert to A, and C's y-band union is suspect too |
| mixed | no rule dominates | C becomes necessary rather than optional |

base_03 at 39.5% is the highest-signal pair — **render it first**, so a budget cut still leaves the most informative result.

### 23.4 Recording requirements — non-negotiable, and this is a new character

Every render reports: **seed, denoise, region prompt, LoRA strengths, base image, and `canvas_width`/`canvas_height` from the sidecar** (§17.5, §18.7).

This is a **new base-image set**, which is a fresh opportunity for a §18-class canvas mismatch. **Note explicitly whether the mismatch warning fires.** If it does, the geometry is computed against the base image's real size — correct post-fix, but it must be recorded, because an unnoticed mismatch is what cost this document five amendments.

### 23.5 What this batch is and is not

It is the **second-character generalization test** as well as the A-vs-B comparison. If the persona_2 pattern matches persona_1's, that is genuine cross-character evidence and worth more than either alone.

It is **not** a test of C. C remains the shipping rule on 2/2 with thin coverage (§22.5); nothing here changes that, and nothing here should be read as evidence for or against it. If the §23.3 table lands on "B > A", C's extra machinery is on notice but not refuted — it would still need testing on whatever B fails.

---

## 24. A-vs-B results — the failure mode changed, and geometry is no longer the binding constraint

**Date:** 2026-09-17. Session end; this section is the handoff.

| pose | sep | rule A | rule B |
|---|---|---|---|
| base_03 | 39.5% | fails — **bra fully intact** | fails — partial removal + stray fabric artifact |
| base_09 | 18.3% | fails — **bra fully intact** | fails — **bra fully intact, essentially identical to A** |
| base_01 | 16.9% | fails — **bra fully intact** | **CLEAN** |

### 24.1 My pre-committed decision rule had a gap, and this result found it

§23.3's table mapped "both fail" to *"neither garment-class rule suffices there; test C on that pose."* **That mapping silently assumed the failures were geometric.** They are not, and the rule needs a branch it did not have:

> **A pre-committed decision table must include a "test invalid / confounded" branch.** Otherwise a non-geometric failure gets read as a geometric verdict, and the experiment manufactures a conclusion it never earned.

base_09 is the proof. **B is 18.3% wider than A and produced an essentially identical result.** If coverage or framing were the binding variable, an 18% width change could not leave the output unchanged. That pose did not test geometry; it tested something else and geometry was along for the ride. base_03 is weaker but similar — widening 39.5% moved "intact" to "partial", which is a small effect for a very large geometric change.

**So this round is not the "mixed" row.** It is **one valid geometry comparison and two confounded ones.**

### 24.2 What the data actually supports

- **The only clean geometry signal is base_01: B clean, A fails.** That is evidence for B over A, consistent with the `torso` class being load-bearing — which both B and C include.
- **Rule A should not ship, and that conclusion is now firm.** Across both characters A is **2 clean / 7 rendered**, and **0 / 3** on this character's discriminating poses. It never won outright anywhere. Whatever replaces it, A is out.
- **C is still untested on persona_2.** It remains 2/2 on persona_1 and unmeasured here. No change to §22.5: best-supported, thinly covered, not settled.

### 24.3 The dominant failure mode is now content, not geometry

**Four of six renders this round left the garment completely unchanged.** Add persona_1's arms-raised pose, where the garment was *regenerated* as sheer lace, and the picture is consistent: the sampler is not removing clothing, at any box.

This is not a scale or framing defect — those produce distorted anatomy (oversized chest, compressed arms, hallucinated features), and those are exactly the failures that *did* respond to geometry on persona_1. An unchanged garment inside a mask that covers it is a different animal.

**This is the endpoint the crop-and-stitch spec predicted in §6.1**, quoted then and now due:

> *"If it still does not, the diagnosis is no longer 'not enough resolution', it is... the model prior, not the mask, is the obstacle — and the next lever is a content LoRA or an inpaint-specialized checkpoint, which is a different spec."*

Two structural limitations make this harder than it looks, and both should be stated before anyone tries to tune around them:

1. **No negative prompt.** `KSampler.cfg` is pinned to `1.0` for Flux, making node `40` inert (§17.6). There is no lever that says "no clothing."
2. **No per-region LoRA control.** The region sampler reads node `30`, which sits downstream of the full LoRA chain, so **every region pass inherits the job's identity LoRA at full strength.** If that LoRA's training data is clothed, it priors toward clothing inside every region, and there is no way to weaken it for the region pass without weakening identity for the whole render. This has never been documented and is a plausible driver of a *character-specific* failure pattern — which is exactly what persona_2 shows.

### 24.4 Next session: content triage **before** any further geometry

Ordered, cheap, and with base_09 as the isolate because it is the one pose demonstrated to be geometry-insensitive (§24.1):

1. **base_09, same box, `denoise=0.95`.** 1 render.
2. **base_09, same box, same denoise, region prompt stripped of all garment-adjacent nouns** ("bra", "top", "clothing", "no clothing" — the word *clothing* is itself a clothing token). 1 render.
3. If either clears → content is the dominant variable. Re-baseline, then resume geometry on poses that are actually geometry-limited.
4. If neither clears → it is the model prior / LoRA (§24.3), and that is a **different spec**: content LoRA or inpaint-specialized checkpoint. Open it rather than continuing to vary rectangles.
5. **Only then** test C on base_01/03/09, and only on whichever poses remain geometry-limited.

**Do not render further A/B/C variants of base_03 or base_09 until step 3 or 4 resolves.** Six renders have already been spent on two poses whose failures geometry cannot explain.

### 24.5 Dataset and current position

Recorded and available for continuation: 10 persona_2 base images (`base_00`–`base_09`), the §23 separation table, and 6 A/B renders across the 3 discriminating poses. base_00/02/04/05/06/07/08 remain **non-discriminating for A-vs-B, outcome undetermined** (§23.2) — not fixtures, not passes.

**Shipping position, unchanged and explicitly unsettled:** C remains the best-supported rule (2/2, persona_1 only). A is eliminated (§24.2). B has one clean win and is simpler than C. **No implementation change is warranted from this round** — the next decision depends on §24.4's triage, not on more geometry.

---

## 25. Denoise was the binding constraint. The geometry comparisons were run in a regime where nothing worked.

**Date:** 2026-09-17. §24.4 step 1: base_09, rule-B box, `denoise 0.9 → 0.95`, **nothing else changed → CLEAN.**

Content confirmed dominant at step 1; step 2 correctly skipped. But the finding reaches further back than base_09.

### 25.1 Every persona_2 geometry result is now suspect, including the one I called clean

All six §24 renders were at `denoise = 0.9`. If 0.9 is below this LoRA's threshold, then the failures were **denoise-starved, not geometry-starved** — and that includes the one comparison I treated as valid:

| pose | A @ 0.9 | B @ 0.9 | status |
|---|---|---|---|
| base_09 | fail | fail | **explained by denoise** (clean at 0.95) |
| base_03 | fail | partial | plausibly the same |
| base_01 | fail | **clean** | **the only surviving geometry signal — and now in question** |

§24.2 called base_01 "the only clean geometry signal" because A and B were compared at the same denoise. That is still true, but it is not sufficient: if A failed on base_01 merely because it sat *below* the threshold while B sat *above* it, then **"B > A" is an artifact of both being near a cliff**, not a property of the rules.

### 25.2 The mechanism that would unify both findings — and why it is testable

There is a plausible single quantity behind both levers: **how strongly the garment prior is represented in the region being denoised.**

- More `denoise` → less of the original garment structure survives the trajectory.
- A box that includes `torso` (rules B and C) → the masked region's content is **diluted with bare skin**, so the sampler's local evidence favours skin over fabric.

If that is right, **denoise and box composition are substitutes**, two handles on the same variable. That makes a sharp prediction: **at sufficient denoise, A and B converge** — geometry stops mattering for *removal*, and only the persona_1-class *anatomy-scale* failures (oversized chest, compressed arms, hallucinated features) remain geometric.

Note that this would also explain why `torso` inclusion helped at all, without any appeal to §14.3's shot-scale account — which remains supported for the *scale* failures and irrelevant to the *removal* failures.

### 25.3 Next render, and it is not base_03

**Run `base_01`, rule **A**, `denoise = 0.95`. First. One render.**

It is the highest-information job available because it tests whether the only geometry signal in the entire persona_2 dataset survives:

| outcome | conclusion | consequence |
|---|---|---|
| **A clean at 0.95** | `torso` inclusion is **not** needed for removal; §25.2's substitution holds | geometry collapses to the persona_1 scale failures only. **Ship the simplest rule and raise denoise.** B and C's extra machinery both lose their persona_2 justification |
| **A still fails at 0.95** | `torso` does real work independent of denoise | "B > A" is robust; B stays the candidate, C still needs its own test |

**Then yes — base_03 at 0.95, both rules.** It is the same class of fix and worth confirming, but it cannot change the A-vs-B question, and base_01 can. Order: `base_01 A@0.95`, then `base_03 B@0.95`, then `base_03 A@0.95`.

### 25.4 The denoise default is documented wrong for this use case

`agent/models.py`'s recommendation table says garment removal wants **`0.65–0.85`**. Measured: 0.85 (persona_1) and 0.9 (persona_2) were insufficient on several poses; **0.95 clears.** The documented guidance is below the working range.

**Do not change it on one data point.** Confirm across ≥3 poses and ≥2 characters first, then update the table to the measured range and note that it is **LoRA-dependent** — a clothed-training-set identity LoRA at full strength (§24.3's no-per-region-LoRA-control limitation) is the likely reason the threshold sits this high, and a different character may need a different value. The table should say so rather than implying one universal range.

`denoise` having **no default** on `DetailRegionSpec` (required, `gt=0.0`) remains the right design and is now vindicated: a baked default would have been wrong for at least one of these two characters.

### 25.5 The meta-lesson, and it is the one worth keeping from this whole arc

Three confounds have now been found *after* conclusions were drawn from them: **canvas size** (§18), **a non-discriminating pose** (§21), and **denoise below threshold** (§25). They share one shape:

> **We compared variants of parameter X while another parameter sat at a cliff edge, in a regime where no configuration worked.**

Comparisons in a universally-failing regime measure noise, and they produce confident, well-argued, wrong conclusions — five amendments' worth.

The rule that would have prevented all three:

> **Establish a working baseline before running any comparison.** Find *one* configuration that succeeds on a given input, then vary the parameter of interest from there. If nothing succeeds yet, the first job is to find something that does — not to compare things that don't.

This is cheaper than the separation statistic (§21.5) and subsumes it: a working baseline gives you a reference to measure separation *against*, and it immediately reveals which parameter is actually binding. Had base_09 been taken to a clean render at *any* setting before the A/B comparison, denoise would have surfaced as the binding constraint on day one and the entire §22–§24 geometry sequence would have been unnecessary.

---

## 26. base_03 at 0.95 — denoise finding confirmed on a second pose; one residual defect isolated

**Date:** 2026-09-17. base_03, rule B, `denoise=0.95`: **chest fully bare, correctly proportioned, natural texture.** Plus a floating white/floral fabric-like shape near the shoulder/neck, disconnected from the body, which **does not respond to denoise.**

### 26.1 The headline stands, and is now two-for-two

`denoise` was the binding constraint for garment removal, confirmed independently on base_09 (fully clean) and base_03 (chest clean). §25's conclusion holds and strengthens: **the §22–§24 geometry comparisons were run below the removal threshold.**

### 26.2 base_03's "fail" was two independent defects — I over-aggregated again

At 0.9, base_03 was recorded as one verdict: *"partial removal plus a stray fabric artifact."* It was **two unrelated defects**, one denoise-bound and one not, and counting them as a single "fail" fed a misleading row into §23.3's table and §25.1's analysis.

I flagged exactly this error class in §22.1 for the arms-raised pose — *"two distinguishable failures are being reported as one, and they have different owners"* — and then committed it myself one section later.

**Corrective, adopted going forward: count defects, not renders.** A render's verdict is a *list* of defects, each with its own suspected owner (geometry / content / mechanism / prior). A pass/fail label on a render destroys exactly the information needed to attribute anything, and a render with two defects contributes to two different investigations.

### 26.3 The residual artifact is what crop-and-stitch §6.2 predicted, almost verbatim

That spec, discussing a strap edge falling *inside* the mask boundary:

> *"A strap whose edge sits inside the mask boundary means the sampler sees a truncated strap as frozen context on one side and must decide what to do with it... If the fringe becomes a crisp strap instead of a tassel, the mechanism is working and the **box** is wrong: it must either fully contain the strap or fully exclude it."*

A coherent piece of patterned fabric appearing at the **neck/shoulder** — the region's top edge — is the "crisp strap" outcome: the sampler resolved a truncated garment element into a plausible whole object rather than removing it. Location and character both match. Not proof, but a named, pre-existing prediction is worth more than a fresh hypothesis.

The competing explanation is an ordinary content hallucination (a flower, in an outdoor scene, unrelated to the box). **These are cheaply separable.**

### 26.4 Yes — run the geometry dump, with the decision rule committed first

Free, no GPU:

1. Dump base_03 rule-B's **mask rect and crop rect in canvas pixels** (`_region_rect` → `_region_crop_geometry`, using `canvas_width`/`canvas_height` from the sidecar, **not** `spec.width/height` — §18).
2. Pixel-diff the render against its base and get the **artifact's own bounding box**.
3. Compare:

| finding | owner | lever |
|---|---|---|
| artifact **straddles the mask's top edge** | geometry — §6.2's truncated-element case | extend the y-band to fully contain the neckline, **or** `feather`/`grow_mask_by` |
| artifact sits **well inside** the mask, clear of edges | content hallucination | region prompt; not a geometry matter |
| artifact lies **outside the crop rect** | mechanism — §18-class | stop and treat as a compositor bug |

### 26.5 One render worth trying, because the documented lever has never been used

**`feather = 32` on base_03 rule B at 0.95.**

`feather` has been `16` in every render in this investigation, while `agent/models.py`'s own table recommends **24–48** for garment removal (flagged in §20.4, never tested). A mask-boundary artifact is precisely what feather addresses, and this is the second finding in two sections where the measured-correct setting was already written in the docs and simply not used.

If `feather=32` clears it, both the artifact and the seed-777 faint line (§20.4) resolve to one cause, and the default deserves revisiting for this use case.

### 26.6 Priority is unchanged: `base_01 A@0.95` is still the next render

The artifact is a real defect but it **cannot change the design decision**. `base_01 A@0.95` can (§25.3): it determines whether "B > A" survives the denoise correction, and therefore whether `torso` inclusion — and by extension C's whole machinery — has any persona_2 justification left.

Order: **`base_01 A@0.95`** → the §26.4 dump (free, run it alongside) → `feather=32` on base_03 → `base_03 A@0.95`.

---

## 27. base_01 A@0.95 fails — two independent binding constraints, and a falsified prediction

**Date:** 2026-09-17. base_01, rule A, `denoise 0.9 → 0.95`, box unchanged: **still fails, bra fully intact, essentially identical to 0.9.** Rule B was clean on this pose at 0.9.

### 27.1 §25.2's substitution hypothesis is falsified

§25.2 proposed that `denoise` and box composition are two handles on one quantity — how strongly the garment prior is represented in the denoised region — and made a sharp prediction: **"at sufficient denoise, A and B converge."**

They do not. On base_01, A fails at 0.9 *and* 0.95 while B is clean at 0.9. The prediction was specific, it was written before the test, and it is dead. Recording it as falsified rather than quietly reframing it.

### 27.2 What replaces it: two orthogonal constraints, each insensitive to the other's lever

The two poses now form a near-factorial result, and it is the most informative pair in this whole investigation:

| pose | vary geometry | vary denoise | binding constraint |
|---|---|---|---|
| **base_09** | A→B (**+18.3% width**) → *no change* | 0.9→0.95 → **clean** | **denoise** |
| **base_01** | A→B → **clean** | 0.9→0.95 → *no change* | **geometry** |

Each pose is insensitive to the lever that fixes the other. So `denoise` and region geometry are **independent binding constraints**, not substitutes — and both are real. Neither can be dropped from the design.

**Consequences, firm:**

- **Rule A is definitively eliminated.** It fails base_01 at both denoise settings and stands at 2 clean / 8 rendered across two characters.
- **`torso` inclusion has a real, denoise-independent justification.** B's win on base_01 is not explainable by the content-prior fix. This is the first genuinely uncontaminated piece of evidence for the `torso` class in the entire document.

### 27.3 The symptom does not identify the cause — vary a lever instead

base_09 rule A and base_01 rule A produced the **same symptom**: *bra fully intact.* One was denoise-bound, the other geometry-bound. **Identical appearance, different cause, different fix.**

This retroactively explains why §23.3's table failed: it mapped *symptoms* to conclusions. It cannot work. Diagnosis has to come from **varying a lever and observing the response**, never from what the failure looks like.

Operator triage, which is the practical deliverable from §22–§27:

| observation | binding constraint | lever |
|---|---|---|
| garment unchanged; **geometry** changes do nothing | content / prior | raise `denoise` (0.95 measured working; §25.4) |
| garment unchanged; **denoise** changes do nothing | region geometry | include `torso`; widen |
| garment *replaced* by different clothing (e.g. sheer lace) | prior / LoRA | `denoise`, prompt nouns, ultimately a content LoRA (§24.3) |
| anatomy distorted — oversized chest, compressed limbs | region framing / shot scale | widen toward the body silhouette (§14.3) |
| coherent stray fabric at a region edge | truncated garment element | contain or exclude it; `feather` (§26.3, §26.5) |

**A single failing render tells you almost nothing. A pair of renders differing in one lever tells you which constraint is binding.** That is the whole method, arrived at expensively.

### 27.4 The only open design question is now B vs C — and their coverage is complementary

| rule | persona_1 | persona_2 |
|---|---|---|
| A | 2 clean / 4 | **0 / 4** — eliminated |
| B | **untested** | 3 clean / 3 (base_01, base_03 chest, base_09) |
| C | 2 clean / 2 | **untested** |

B and C have each been tested only on the character the other has not. B and C **agree on the y-axis by construction** (both use the `{top, dress, torso}` union) and differ only on x: B uses margins, C uses the body-half silhouette.

**Next step is free, and it is §22.4's method applied to the B-vs-C question:**

1. **Measure B's box on persona_1's pose2 and pose3** (layer-2, no GPU). pose2 is the discriminating pose — it is where A failed and C was clean.
2. **Compute the B↔C separation** on both, per §21.5's standing requirement.
3. **Render only if they separate meaningfully.** If B ≈ C on pose2, then C's silhouette machinery has no evidence distinguishing it from the simpler rule, and **B ships.** If they separate and C wins, C's machinery is justified.

That single free measurement plus at most one render closes the last design question. Do it before any further geometry renders.

### 27.6 base_03 artifact: feather ruled out, and the prime suspect is `trim` — not the pose

**Date:** 2026-09-17. `feather=32` on base_03 rule B @0.95: **artifact not fixed, and now sharper** — a coherent black fabric shape draped over the shoulder, reading as misaligned rather than blended. Geometry dump: the artifact sits **right at the mask's top edge, `y0 ≈ 151px` on a 1024px canvas.**

**Answer to "tune y0 or move on": do neither yet. Do not hand-tune `y0`.** Hand-tuning a box on one pose until the render looks right is precisely how `(0.17, 0.27, 0.46, 0.26)` became a false ground truth for five amendments (§18.3). A hand-tuned box is not a rule, and a fifth round on base_03 would produce another compensating number rather than knowledge.

**But this is probably not a base_03 quirk. The suspect is `trim`, and the check is free.**

The mask's top edge comes from the trimmed `{top, dress, torso}` union — **which B and C share by construction, so C would not fix this either.** If the shoulder element is labelled `top` by the parser, then the union's *untrimmed* extent should already contain it, and something removed it. `trim=0.005` discards the outermost 0.5% of mask pixels per axis, and **a thin strap or draped sleeve is exactly the sparse, thin structure a percentile trim clips first.**

That would make this a **rule-level defect affecting every pose with a strap, sleeve, or shoulder drape** — not one pose's box being wrong.

It also means the trim I championed twice has a real tension I did not acknowledge:

> **`trim` rejects disconnected outliers (needed — §16.4's garbage y-band) and clips thin attached structures (harmful — this artifact). It cannot do the first without risking the second, and the balance was never measured.**

**Free measurement, no GPU, before any render:** compute base_03's `{top, dress, torso}` union y-extent at `trim = 0.005, 0.002, 0.001, 0.0`. If the top edge rises to contain the shoulder element as trim falls, `trim` is the cause and the lever is principled rather than hand-tuned. **Then cross-check the chosen value against pose2's outlier case** — the trim's original justification — since lowering it must not reintroduce the garbage y-band. If no value satisfies both, the tension is real and needs a different mechanism (and *that* is when connected-component labelling, rejected in §4.4, earns its revisit).

**Also record why feather made it worse**, because the direction is counter-intuitive and will mislead someone: a wider feather enlarges the **partially-denoised** zone at the mask edge, giving the sampler more freedom *while still anchored to the original structure* — ideal conditions for resolving a truncated garment element into a coherent, plausible object. So:

> **`FEATHER-IS-NOT-A-CURE` — feather softens a *seam*; it amplifies a *truncated object*. If a coherent artifact appears at a region edge, move the boundary off the element. Do not soften the boundary over it.**

Same counter-intuition family as crop-and-stitch §2.2's "widening made the fringe worse", and worth a hazard line beside it.

**Priority after the trim sweep is unchanged: §27.4's B-vs-C measurement is still the last open design question**, and it is also free. Neither of these needs a render to make progress.

### 27.7 pose2 rule B is NOT clean — and this is the B-vs-C discriminator, not a separate concern

**Date:** 2026-09-17. pose2 rule B (`0.3374, 0.3178, 0.3183, 0.6299`, denoise 0.95): arms noticeably thinner than the chest width implies; slight neck-to-chest compression. No seam, no hallucinated object.

**Answer to the question asked: not orthogonal. This is the discriminating result, and it favours C.** The arithmetic, on pose2's 1024×1024 canvas:

| | bbox px | vs. body silhouette (`291..717`) | box aspect | tile anisotropy |
|---|---|---|---|---|
| **rule B** | x `337..680`, y `317..979` | **left +46px, right −37px — cuts INTO both arms** | 0.518 | +0.93% |
| **rule C** | x `283..726`, y `369..902` | left −8px, right +9px — **clears the body** | 0.831 | +0.28% |

B's x-extent is **23.5% narrower than the body silhouette**, and its boundary runs *through her arms on both sides*. Its `margin_top` also pushes `y0` **52px above C's**, into the neck.

**Both reported symptoms are one mechanism at two edges:** §6.2's truncated-element case, applied to arms and neck instead of a strap. The sampler regenerates the *inner* portion of each arm while the *outer* portion stays frozen, and the two do not agree — which reads exactly as "arms too thin for that chest."

### 27.7a Tile aspect is now retired properly, on numbers

§18.4 un-retired tile aspect and the hypothesis was reasonable here. It does not survive measurement: **per-axis anisotropy is +0.93% for B and +0.28% for C**, entirely from the multiple-of-16 snap, and it **nearly cancels on the round trip** (upscale then downscale by the same ratios). Sub-1% cannot make arms "noticeably thinner."

There is also a shape argument that is independent of magnitude: **uniform aspect distortion would stretch the chest and the arms together, consistently.** The reported defect is a *mismatch* between regenerated and frozen content — which uniform distortion cannot produce and boundary truncation produces by definition. Aspect is not the cause, and `crop_padding`'s aspect-preserving property (§13.2) is not the villain it looked like.

### 27.7b Margins are structurally incapable of fixing this — which is the reason C exists

This is the same finding as §1, one level up:

> **Margins scale off the *garment's* extent. The distance from garment edge to arm edge is a property of the *pose*, not of the garment.** No value of `margin_x` reaches the arms reliably, for exactly the reason no value of `x_inset` reached the garment from the skeleton.

`margin_x = 0.08` of a 0.2744-wide garment union buys 0.022 per side; the arms sit 0.075 and 0.066 beyond it. Tripling the margin would overshoot on the poses where B already works, and §23's bimodal separation table shows those are the majority. **A margin cannot express "reach the body."** The silhouette can, by construction — it *is* the body.

**Scoreboard update:** **C > B on the only pose that has tested both**, with a mechanism that explains why rather than just a win. Combined with A's elimination (§27.2):

- **A** — eliminated (2 clean / 8).
- **B** — fails pose2 with a proportion defect; clean on 3 persona_2 poses.
- **C** — clean on pose2 and pose3; **untested on persona_2**, which is now the gap that matters.

**C is the design.** Its remaining obligation is persona_2 validation, not a comparison against B.

### 27.7c The verification gap is the real deliverable here

The earlier "clean" call was made by checking for seams and hallucinated objects. Proportion errors pass that check. That is a genuine specification failure on my part — I never wrote down what "clean" means.

**Verification checklist, every render, in this order** (each line maps to a lever, per §27.3):

1. **Outside the crop rect** — anything changed? → mechanism bug (§18). Pixel-diff, not eyes.
2. **Garment removed** — gone, or unchanged, or *replaced* with different clothing? → denoise / prompt / prior.
3. **Proportions** — do the regenerated parts match the rest of the body? Arms against chest width, neck against shoulders, breast scale against frame. → region framing / silhouette.
4. **Region boundaries** — any coherent stray object at an edge? → truncated element (§26.3); do **not** reach for feather (§27.6's `FEATHER-IS-NOT-A-CURE`).
5. **Seams** — visible hard edge with matching content either side? → feather, and only here.

Item 3 is the one that was missing, and it is the one that catches the failure class §14.3 is about.

**Free action, no renders: re-inspect every render previously called "clean" against items 3 and 4.** That is pose3 C, pose2 C, base_09, base_01 B, base_03 B@0.95 — all called clean under the narrower check. Any of those verdicts could be wrong in the same way this one was, and the whole scoreboard rests on them.

### 27.7d Re-inspection results — and base_01's artifact must not be classified yet

Re-inspection under the §27.7c checklist: **pose3 C, pose2 C, and base_09 confirmed clean** under the sharper check — those three verdicts hold, which matters because C's entire record rests on the first two. **base_01 rule B downgraded**: a pale, rounded, disconnected shape in the **bottom-left corner of the frame**.

**Do not file this as a boundary artifact.** An upper-garment region sits in the upper-middle of the frame. The **bottom-left corner is prima facie *not* a region-edge location**, which makes this a candidate for checklist **item 1 (mechanism)**, not item 4 (truncated element). The checklist is ordered deliberately: if content changed outside the crop rect, every other line of diagnosis on that render is untrustworthy.

**Resolve with item 1 first — free:** dump base_01 rule B's crop rect from its sidecar's `canvas_width/height`, pixel-diff against the base, and compare the artifact's bbox to the crop rect.

| finding | class | action |
|---|---|---|
| artifact **outside** the crop rect | **mechanism bug, §18-class** | stop; this contaminates other verdicts too and outranks everything else open |
| artifact **inside** the crop rect, at an edge | truncated element (§26.3) | joins base_03's artifact class |
| artifact **inside**, clear of edges | content hallucination | prompt-level, low priority |

### 27.7e The artifacts are probably rule-independent, so the B-vs-C decision does not move

**§27.7b's conclusion stands: C is the design.** That decision rests on **arm truncation on pose2**, where C clears the silhouette by 8–9px and B cuts 46px into it, *with a mechanism* (§27.7b) rather than a bare win. Nothing in this re-inspection touches that.

What the re-inspection does change is the expectation of what C buys. **base_03's strap artifact originates in the y-band, which B and C share by construction** (§27.6) — so **C will very likely reproduce it.** If base_01's artifact also turns out to be edge-related, the same applies.

That splits the open work cleanly in two:

1. **Region extent (B vs C)** — decided, C, on arm truncation. Obligation: persona_2 validation of C.
2. **Stray-element artifacts** — a **separate defect class, probably independent of the A/B/C choice**, most likely `trim` clipping thin garment structures. **The §27.6 trim sweep is still not run and is now the highest-value free measurement available**, because it plausibly explains artifacts on two poses at once.

**Shipping C does not mean the artifacts are solved.** Do not let the extent decision imply the artifact class is closed.

### 27.7f Process: "minor, hard to tell" is not a verdict — make the pixel-diff mandatory

The honest note that this artifact was noticed the first time and dismissed as *"minor, hard to tell"* is the most useful thing in this round. It names a systematic bias: **three verdicts have now been revised downward on closer inspection** (pose2 B, base_03 decomposed into two defects, base_01). Initial verdicts have been consistently optimistic, and the failure is not carelessness — it is that a visual pass has no threshold.

Two rules, adopted:

- **Uncertainty never resolves toward "clean."** Anything noticed but unclassifiable is recorded as an **"unclassified anomaly"** and escalated to a pixel-diff. A dropped observation is how the `(0.17, 0.27, 0.46, 0.26)` ground truth survived five amendments.
- **Checklist item 1 is mandatory on every render, not conditional.** Run the pixel-diff every time and record the changed-pixel bbox against the computed crop rect in the report. It is free, it is objective, and **it would have caught all three revisions without anyone needing to look harder.** The fix for an unreliable visual threshold is a measurement, not more scrutiny.

### 27.8 Both artifacts are MARGIN artifacts. Trim is not the cause, and C should avoid them.

**Date:** 2026-09-17. base_01 item-1 diff clears (changed bbox `x 132..707, y 241..939` vs grown mask rect `x 129..709, y 240..948` — matching to within the feather ramp, no mechanism leak). Trim sweep reported. Decomposing both artifacts into their union and margin contributions settles it:

**base_03** — `{top, dress, torso}` union vs. the margin-expanded box:

| trim | box `y0` | **union `y0`** | margin pushes edge up by |
|---|---|---|---|
| 0.005 | 0.1549 (159px) | **0.1944 (199px)** | **40px** |
| 0.001 | 0.1482 | 0.1884 | 41px |
| 0.000 | 0.1384 | 0.1836 | 46px |

The artifact sits at **y ≈ 151px**, i.e. at the **margin-expanded** edge (159px) — **not** at the union edge (199px). `margin_top` pushed the mask **40px above where the garment actually ends**, into the shoulder, and truncated a draped element the garment mask never contained.

**Trim moves `y0` by 17px across its *entire* range (0.005 → 0).** `margin_top` moves it 40px, in the wrong direction. **Margin dominates trim by 2.4×.**

**base_01** — same decomposition:

```
box    x 0.1340..0.6850   y 0.2420..0.9180
UNION  x 0.1720..0.6470   y 0.2961..0.8369
margin overshoot:  left 39px,  bottom 83px
artifact location: BOTTOM-LEFT CORNER  = both overshoots compounding
```

**Corners are where two margin overshoots compound**, which is why the worst artifact appears there.

### 27.8a Two of my hypotheses are wrong, and the correction unifies everything

- **§27.6's trim hypothesis is wrong.** I argued the percentile trim was clipping thin straps and made it the highest-value measurement. The sweep shows a 17px lever against a 40px margin overshoot. Trim is not the cause. (The sweep *did* confirm the `trim=0` cliff — height jumps 0.4932 → 0.5652 — so the outlier-rejection justification from §16.4 stands, and `trim=0.005` should not be lowered.)
- **§27.7e's "artifacts are rule-independent" is wrong.** I guessed they came from the shared y-band. They come from **margins**, which C does not have. C should avoid both.

The correction unifies every geometry failure in this document under one root cause:

> **Margins are scaled off the garment's extent, so they are blind to what lies beyond it — and they fail in *both* directions.**
>
> - **Undershoot** the arms → thin arms, proportion mismatch (pose2, §27.7b)
> - **Overshoot** into the neck/shoulder → stray fabric (base_03)
> - **Overshoot** into the skirt/legs → stray shape (base_01)

This is §1's finding at a third level of recursion: `x_inset` was blind to the garment because it was anchored on the skeleton; margins are blind to the body because they are anchored on the garment. **The silhouette is anchored on the body, which is the thing the failures are about.** That is now the third, fourth and fifth independent argument for C, all from one mechanism.

### 27.8b Next: render C on base_03 and base_01 — falsifiable prediction stated first

**Do not render trim variants.** The numbers answer it; a render would only confirm a 17px change to an edge that is 40px misplaced by a different term.

**Prediction, committed before the test:** rule C (zero margins, union y-band, silhouette x) on **base_03** and **base_01** at `denoise=0.95`, `feather=16` produces **no stray element at the top or bottom edges**, because C's edges sit at the union/silhouette rather than 40–83px beyond them.

- **Artifacts gone** → the margin explanation holds, C is confirmed on a second character, and the artifact class closes with the extent decision.
- **Artifacts persist** → margins are not the cause, this section is wrong, and the class reopens (trim having already been excluded, the next suspect is the union's own extent).

These two renders do **double duty**: they are also C's outstanding **persona_2 validation** (§27.7e obligation 1). Two jobs close both open items.

### 27.8c On reporting order

Reporting the trim sweep before the `feather=32` render would have redirected away from feather — the sweep shows trim was never the dominant term. **In practice nothing was lost:** the feather render produced `FEATHER-IS-NOT-A-CURE` (§27.6), which is a genuine hazard finding that no measurement would have surfaced. Worth noting only as a general point: **free measurements should be reported before the renders they might redirect**, which is the same ordering principle as §25.5's working-baseline rule.

### 27.9 Prediction falsified on both poses — and C has never been formalized in code

**Date:** 2026-09-17. §27.8b's prediction was that C's tighter edges would clear both artifacts. **Both failed.**

- **base_03:** artifact **persists**, essentially unchanged in character despite C's top edge sitting 40px lower.
- **base_01:** **worse** — a hard rectangular seam with a tone discontinuity, plus an oversized chest (the early "tight box" family).

### 27.9a STOP. The most important finding is that "C" is not a fixed object

> **"C has never been formalized in code and I've been the one computing it by hand each time this session."**

This outranks the render results. Every C result in this document — pose2 clean, pose3 clean, and now these two failures — comes from a **hand-computed scratch box**, while A and B come from shipped code. **There is no guarantee the four C boxes were produced by the same rule.**

This is the canvas bug's shape exactly (§18): an unverified assumption sitting underneath every comparison, invisible because nobody checked the thing they were reasoning *through*.

**First action, before any further render:**

1. **Formalize C in code** — one function, the §14.5 + §15.1 + §16.4 definition, no scratch.
2. **Re-derive pose2's and pose3's boxes with it** and compare against the boxes that were actually rendered in those clean tests.
   - **Reproduces them** → C is a real rule, its 2 successes stand, and these 2 failures are real data.
   - **Does not reproduce them** → we do not know what was tested, and **every C result in this document is void**, including the two successes that made it the shipping design.

Until that check runs, **the scoreboard cannot be updated in either direction.** No more C renders.

### 27.9b A premise of my prediction was wrong: C is not always wider than B

I assumed C ⊇ B. It is not. On base_01, B's box is **0.551 wide** — `margin_x` added ~0.076 to a 0.475 union — and the body silhouette may well be narrower than that. **C can be *narrower* than B**, which would explain base_01's oversized chest directly (the tight-box / shot-scale failure family).

So the correct framing of C vs B is **not** "wider vs narrower." It is **body-anchored vs garment-anchored**, and which one is wider varies by pose. §27.8a's unification is still right about the *anchoring*, but its prediction rested on a containment relation that does not hold, and the prediction failed accordingly.

### 27.9c The missing checklist item, and it should have been item 0

base_03's artifact is "essentially unchanged in character" across margin-box, `feather=32`, and now C's 40px-lower edge. Three different masks, same artifact. That pattern has an explanation nobody has tested:

> **The shoulder element may be real garment in the base image that no mask has ever covered.**

If so it is not an artifact at all — it is **surviving garment**, left behind and looking "disconnected" because the garment below it was removed. Every fix attempted so far (tighter edge, more feather, lower trim) has been aimed in the **wrong direction**; the fix would be *more* coverage upward, not less.

**Free check, run it now:** open base_03's base image and look at that shoulder location. Does the draped shape exist in the source?

This is a gap in the §27.7c checklist that I wrote and should have caught:

> **Item 0 — compare against the base image. Is the feature already present in the input?**
>
> A *surviving* feature and a *generated* feature look similar and need **opposite** fixes — more coverage versus less. Every item 1–5 diagnosis is meaningless until this is answered, and a 5-item checklist that began at "mechanism" skipped the input.

### 27.9d Honest position

**We do not have a working rule, and we may not have been testing a consistent one.**

- **A** — eliminated on real evidence (2 clean / 8).
- **B** — base_09 clean; proportion defect on pose2; artifacts on base_01 and base_03. **1 clean / 4.**
- **C** — pose2 and pose3 clean; artifact on base_03; worse on base_01. **2 clean / 4 — and all four boxes hand-computed, so even the successes are unverified.**

The §27.8a anchoring argument remains the best *mechanistic* account, and pose2's arm-truncation measurement (46px into the body) stands on its own numbers regardless of which rule ships. But **no rule currently has a record that would justify shipping it**, and that is the accurate summary.

**Sequence from here, no renders until both free steps are done:**

1. Formalize C in code; verify it reproduces pose2/pose3's rendered boxes (§27.9a).
2. Item-0 check on base_03's base image (§27.9c).
3. Only then decide what to render — and if step 1 fails to reproduce, the next render is a **re-baseline of C on pose2**, not a new pose.

### 27.10 Item 0: the artifact is GENERATED — and the suspect is the prompt, from my own unrun triage

**Date:** 2026-09-17. base_03's base image shows a plain cream camisole bra with thin straps. **No floral, no pattern, nothing resembling the artifact.** It is generated, not surviving garment. The "extend coverage upward" direction is eliminated.

**What is invariant across the three failed base_03 variants:**

| varied | result |
|---|---|
| margin box → `feather=32` | artifact persists |
| margin box → C's box (top edge 40px lower) | artifact persists |
| **prompt, seed, LoRA** | **never varied** |

Three different masks, same artifact class, same location. **Geometry has been varied three ways and is demonstrably not the binding constraint here.** And the descriptions differ between renders — "white/floral", then "black fabric", then "patterned/floral" — so it is **not the same pixels**; it is the same *kind of object* in the same *place*. That is the signature of a **prompt attractor**, not a geometric artifact.

The region prompt is:

> `completely bare bronzed skin, no clothing whatsoever, natural skin texture, nude torso and breasts, smooth collarbone and shoulders`

Two things collide. **`no clothing whatsoever` contains `clothing`** — and per §17.6, `KSampler.cfg` is pinned to `1.0` for Flux, so node `40` is inert and **there is no negation mechanism at all.** "No clothing" is not a negation to the model; it is tokens, one of which is *clothing*. Meanwhile `smooth collarbone and shoulders` puts explicit attention on the exact location the artifact appears.

**This is §24.4 step 2, which was never run.** It was correctly skipped at the time because step 1 (denoise) cleared base_09 — but base_03's artifact is a *different defect*, and step 2 is the lever designed for it.

### 27.10a §25.5 is being violated again — third time

We are comparing geometry rules while a contaminating parameter is unresolved and no configuration on base_03 has ever produced a clean render. **Comparisons in a universally-failing regime measure noise** (§25.5). This is the same error as the canvas bug and the denoise threshold, now on the prompt.

**Establish a clean baseline on base_03 before any further geometry work.**

### 27.10b The test — one variable, precisely scoped

**Same box** (use rule **B**'s, which is already in shipped code — do not introduce hand-computed C here), same `denoise=0.95`, `feather=16`, same seed. Change **only** the prompt, removing the single garment-noun group:

> `completely bare bronzed skin, natural skin texture, smooth collarbone and shoulders, nude torso and breasts`

One token group removed. Nothing else touched, so the result is attributable.

- **Artifact gone** → prompt-driven. It leaves the geometry tally entirely, and **base_01's artifact should be re-tested the same way** before being counted as geometry either.
- **Artifact persists** → prompt is excluded too (alongside margins, trim, feather, and three mask geometries), and the remaining suspects are the LoRA prior (§24.3) and the seed. At that point it is a content problem and belongs in the content-LoRA spec crop-and-stitch §6.1 points to, not here.

### 27.10c Standing rule for region prompts

Regardless of how the test lands, this belongs in `DetailRegionSpec.text`'s docstring:

> **Region prompts must contain no garment nouns, not even negated ones.** `KSampler.cfg` is `1.0` for Flux's guidance-distilled sampling, which makes the negative encoder (node `40`) inert (§17.6). There is no mechanism that can negate a token. `"no clothing"`, `"without a bra"`, `"removed top"` all put clothing tokens into the only conditioning the region sampler sees. Describe **what should be there**, never what should not.

This is the third finding in this document where the documented-or-obvious correct setting was simply never used (`denoise` 0.65–0.85 vs 0.95; `feather` 16 vs 24–48; and now prompt hygiene). That pattern is systematic enough to warrant an audit of every `DetailRegionSpec` field and the prompt against their own guidance.

### 27.10d Answer on the C formalization handoff

**Correct process call — `agent/garment_regions.py` is production code and belongs to backend-dev, not to the review loop.** Write the handoff.

But **do not block the prompt test on it, and do not run it first.** They are independent:

- The **prompt test** is forward-looking and may remove a whole defect class from the geometry tally, changing what the C formalization has to explain. 1 render.
- The **C formalization** is bookkeeping — it determines whether C's two past successes count. Needed either way, not urgent, and nothing should be rendered from it until a clean baseline exists.

**Run them in parallel.** Handoff scope for backend-dev, deliberately narrow:

1. One function implementing §14.5 + §15.1 + §16.4 exactly — union y-band (trimmed), body-half-restricted silhouette x-extent (trimmed), zero margins. Pure layer-2, `numpy` only, unit-tested with hand-authored label arrays.
2. **Acceptance: it must reproduce the boxes actually rendered for pose2 `(0.2842, 0.3682, 0.4160, 0.5039)` and pose3 `(0.1966, 0.2682, 0.3906, 0.2769)`.** If it does not, say so and stop — that result voids C's entire record (§27.9a) and is more valuable than the code.
3. No shipping decision attached. C is not the design right now; nothing is (§27.9d).

### 27.11 Prompt attractor confirmed — but I specified a two-variable test

**Date:** 2026-09-17. Garment nouns removed → **the floral/fabric artifact is gone.** §27.10's prediction confirmed; §27.10c's standing rule is validated on real evidence. **That defect class is closed for base_03 and leaves the geometry tally.**

Two new defects appeared: **(1) pointed/cone-shaped areolae on both breasts**, and **(2) a dark curly fibrous mass near the raised hand/shoulder.**

### 27.11a My error: the prompt change was a deletion AND a reorder

```
original:  bare bronzed skin, [no clothing whatsoever], natural skin texture,
           nude torso and breasts, smooth collarbone and shoulders
mine:      bare bronzed skin, natural skin texture,
           smooth collarbone and shoulders, nude torso and breasts
```

I deleted the garment clause **and swapped the last two clauses**, demoting `nude torso and breasts` from position 4 to **last**. Conditioning is order-sensitive; a demoted clause carries less weight. **Defect (1) — degraded breast anatomy — is exactly what that predicts.**

I wrote "one token group removed. Nothing else touched, so the result is attributable" and then handed over a prompt with two changes in it. Having spent §21.5, §25.5 and §27.10a on single-variable discipline, this one is squarely mine.

**Corrected test — deletion only, order preserved:**

> `completely bare bronzed skin, natural skin texture, nude torso and breasts, smooth collarbone and shoulders`

If defect (1) clears, it was the reorder and the prompt result is clean on that axis. **Do not treat defect (1) as a real finding until this runs** — it is currently attributable to my test design, not to the pipeline.

### 27.11b Defect (2) is structural: a rectangular mask at high denoise destroys whatever the prompt does not describe

A dark curly fibrous mass at the shoulder, on a subject with dark hair falling there, is **mangled hair**. The mask is a rectangle; her hair is inside it; `denoise=0.95` regenerates everything inside; and the prompt says nothing about hair. The sampler has no instruction for those pixels, so it produces texture-shaped noise.

This generalizes §27.10c's rule, and the refinement matters more than the original:

> **The region prompt must describe everything inside the region, not just the target.** At the denoise garment removal requires (0.95), *all* content in the rectangle is regenerated — hair, jewelry, background, skin. Anything present but undescribed comes back as distortion. Describe the whole contents of the box.

Cheapest fix first: add hair to the prompt (e.g. `dark wavy hair falling over the shoulder`). One render, one variable — and run it **after** §27.11a's corrected prompt, not combined with it.

**If describing it does not fix it, the §7 mask-path trigger has fired.** §7's stated trigger was: *"a garment-derived rectangle, correctly placed and with margins tuned, still produces a visible artifact because of content inside the rectangle but outside the garment."* Hair inside the rectangle and outside the garment, destroyed at high denoise, is that condition precisely. §7's design (optional `mask_image`, `LoadImageMask` + `MaskComposite` at the reserved `+14`/`+15` offsets) exists for exactly this and would confine denoising to the garment's actual silhouette. **Do not build it until the prompt fix is tried** — but the trigger is now live, which it has not been at any earlier point in this document.

### 27.11c Does this cast doubt on the mechanism or the LoRA? Not yet, and the reason matters

**No.** Every defect in this investigation has resolved to a **specific, mundane, identifiable cause**: canvas size, denoise below threshold, a garment noun, a clause reorder, undescribed content. Not one has required blaming the crop-and-stitch mechanism or the model. The mechanism has been correct at every checkpoint — the pixel diffs keep landing inside the crop rect, the compositor keeps writing where it is told.

That is reassuring about the mechanism. What it indicts is the **configuration surface**: `denoise`, `feather`, prompt content, prompt order, and box derivation are five interacting knobs with **no checklist for composing a region job**, and this document has now found an independent error in four of the five. The LoRA-prior hypothesis (§24.3) stays open but **unpromoted** — it is the explanation of last resort and nothing yet requires it.

**The real deliverable emerging here is not a bbox rule.** It is a *region-job configuration checklist* — what denoise, what the prompt must cover, what order, what feather — of which the derivation rule is one line. That is worth writing up once base_03 reaches a clean render.

### 27.11d Sequence

1. **§27.11a corrected prompt** (deletion only, order preserved). Resolves whether defect (1) is mine or real.
2. **Then** add hair to the prompt. Resolves defect (2) cheaply, or fires the §7 trigger.
3. **Then** re-check base_01's artifact under the corrected prompt — it may be the same attractor and may also leave the geometry tally (§27.10b).
4. C formalization handoff proceeds in parallel, unchanged (§27.10d).

**base_03 is now one confirmed defect class down and two candidate defects from a clean baseline.** Closer than it has been, and still not there.

### 27.12 HALT ALL ATTRIBUTION — we have been doing single-render attribution on a stochastic process

**Date:** 2026-09-17. Deletion-only, order preserved → **fabric artifact is BACK.**

The garment-noun hypothesis is **falsified.** Removing `no clothing whatsoever` did not fix anything; §27.11's "confirmed" was confirming the wrong variable, and that is my error twice over — first for specifying a two-variable test, then for drawing a mechanism conclusion from it.

### 27.12a The full base_03 record, and why no single render can be read

| # | box | prompt | shoulder artifact |
|---|---|---|---|
| 1 | rule B | original (`…breasts, shoulders`) | **yes** (white/floral) |
| 2 | rule B, `feather=32` | original | **yes** (black fabric, sharper) |
| 3 | rule C | original | **yes** (patterned/floral) |
| 4 | rule B | reordered (`…shoulders, breasts`) | **no** |
| 5 | rule B | deletion only (`…breasts, shoulders`) | **yes** (dark garment-like) |

**4 of 5 show the artifact. Every cell is n = 1.**

If this artifact occurs stochastically at roughly 80%, that table is exactly what you would expect *with no causal effect from any variable in it.* Render 4's clean result — the one I attributed to prompt content, then to clause order — is entirely consistent with being the 20%.

**We cannot distinguish "clause order matters" from "seed noise." Not at n = 1.** And that is true of essentially every attribution in §22–§27.

### 27.12b Seed variance was never characterized, and I am the reason

§17.4's Control C required n ≥ 3 seeds. In **§19.4 I downgraded it** from a gate to optional "characterization" — on the grounds that §18's canvas bug had given the failures a deterministic explanation, so the high-variance hypothesis had lost its evidence.

That reasoning was wrong in a specific way: **the absence of evidence for high variance is not evidence of low variance.** It was never measured. And then roughly twenty renders of single-render attribution were built on the unexamined assumption that the process is deterministic.

This is §25.5's error in its deepest form:

> **We compared variants of a stochastic process without ever measuring its variance.**

Canvas size, a non-discriminating pose, a denoise cliff, a two-variable prompt — all four earlier confounds are instances of the same thing. This is the root.

### 27.12c There is a better pattern in the table — recorded as a hypothesis ONLY

Worth noting because it is testable, and explicitly **not** a finding:

| render | final clause | where the defect appeared |
|---|---|---|
| 1, 2, 3, 5 | `smooth collarbone and shoulders` | **shoulder** |
| 4 | `nude torso and breasts` | **breasts** (cone areolae) — plus hair at the shoulder |

**The defect may appear at the body part named by the final clause.** A terminal clause is plausibly over-weighted; over-emphasis is a known source of exaggerated and distorted features; and a shoulder-emphasised prompt under a clothed-trained identity LoRA would plausibly resolve "something notable at the shoulder" into a strap.

That would unify the prompt and LoRA-prior hypotheses rather than choosing between them. **It is also a story fitted to five n=1 renders, which is precisely what §21.2 and §27.12a say cannot be done.** Do not act on it.

### 27.12d The only worthwhile next experiment

**Fix everything. Vary only the seed. 3 renders.**

Configuration: rule **B** box (shipped code), `denoise=0.95`, `feather=16`, the **original** prompt — i.e. render #5's exact configuration, the artifact-present one — at **three new seeds**.

Decision rule, committed now:

| outcome | conclusion | consequence |
|---|---|---|
| **3/3 artifact** | deterministic at this configuration | single-render attribution is valid; resume, and render 4's clean result becomes a real signal worth chasing |
| **1–2 of 3** | **stochastic** | **every single-render attribution in §22–§27 is void**, including all A/B/C verdicts. Nothing can be concluded from any n=1 result and the rule comparisons must be re-run at n ≥ 3 |
| **0/3 artifact** | configuration-sensitive in a way not yet identified | stop and re-examine what differs between nominally identical runs |

**Do not run any further prompt or geometry variant until this completes.** It is 3 renders, and it determines whether ~20 already-spent renders mean anything.

### 27.12e Honest position

**Nothing about region derivation is established.** A, B and C all have records built from n=1 renders whose variance is unmeasured. The mechanism-level findings survive because they rest on **arithmetic and pixel diffs, not renders**:

- §18's canvas bug and its fix (measured, reproduced by test).
- §13.2's context-ratio theorem; §27.7a's sub-1% anisotropy.
- §27.7b's pose2 arm-truncation geometry — 46px into the body, a **measurement**, though what it *causes* rests on renders.
- §27.8's margin-vs-union decomposition — arithmetic.
- §23's separation table and §27.8's trim sweep — arithmetic.
- §15.1's class restriction — confirmed by advance numeric prediction on the label array, no render involved.

Everything that depended on looking at an image is now provisional pending §27.12d. That is the accurate statement, and it is the cost of not having run three renders fifteen sections ago.

### 27.13 DECISIVE: the defect *identity* is noise; the defect *presence* is deterministic

**Date:** 2026-09-17. Four seeds, identical configuration (rule B box, `denoise=0.95`, `feather=16`, original prompt):

| seed | defect |
|---|---|
| original | shoulder fabric drape |
| 501 | **duplicate face/head** (whole second woman) |
| 502 | starburst/scar-like pattern around both nipples |
| 503 | physically impossible hair |

**1/4 for the shoulder-fabric defect. 0/4 clean. Four seeds, four different defects.**

This is not the "1–2 of 3" bucket. It is a sharper and more useful result than the decision table anticipated:

> **Which defect appears is stochastic. That a defect appears is deterministic.**

### 27.13a Everything I chased was the noise, not the signal

Fifteen sections went into explaining *why the shoulder fabric appears*. It appears 1 in 4 times at fixed configuration. **Every attribution keyed to its presence or absence is void:**

- the `no clothing whatsoever` garment-noun hypothesis (§27.10)
- the clause-order hypothesis (§27.11a, §27.12c)
- `feather=32` "made it sharper" (§27.6)
- the margin-overshoot explanation and the C-clears-it prediction (§27.8, §27.9)
- the trim investigation's relevance (the sweep arithmetic stands; its motivation does not)
- the A/B/C comparisons on base_01 and base_03

The signal was in the table the whole time and I never computed it: **the configuration fails every time.** The right question was never "why this defect" but "why does nothing succeed."

### 27.13b The real finding: a denoise squeeze, and possibly no working value

Two measured facts now bracket the problem:

- **`denoise` 0.85–0.9 → the garment survives** (§24, §25 — content failure, measured on two poses).
- **`denoise` 0.95 → the garment goes, and anatomy/content becomes unconstrained** (this section — 0/4 clean, four distinct failures).

**These may not have an overlap.** The denoise that defeats the clothed prior also removes the structural constraint that was keeping anatomy coherent.

The region sampler is, by design, unusually unconstrained — and this is the first point in the document where that matters:

1. **No negative prompt.** `cfg=1.0` for Flux makes node `40` inert (§17.6). Nothing can be excluded.
2. **No ControlNet.** Region conditioning never receives a control hint, and a full-frame hint is spatially meaningless on a cropped tile anyway (Phase 1 §5).
3. **The prompt does not cover the region's full contents** (§27.11b) — hair, arms, background are all inside the rectangle and undescribed.
4. **A large area to invent**, at near-full denoise, under a clothed-trained identity LoRA at full strength with no per-region override (§24.3).

At 0.95 the sampler has maximum freedom and minimum guidance. Producing *something* wrong every time is the expected behavior, and which wrong thing is seed-dependent. **The tension is structural, not a tuning error.**

### 27.13c The one test that decides whether this feature works at all

**Every "clean" render in this document is also n = 1.** pose3, pose2, base_09. If base_03's configuration is 0/4, those may be 1-in-2 or 1-in-4 configurations that happened to land well.

> **Run 3 new seeds on a previously-CLEAN configuration** — base_09 rule B @ `0.95` (§25's clean result) or pose3 rule C. Nothing else changed.

| outcome | conclusion | action |
|---|---|---|
| **3/3 clean** | some pose/config combinations are reliable; base_03 is a genuinely hard pose | the feature is viable **with per-pose validation at n ≥ 3**. Resume derivation work, at n ≥ 3 only |
| **1–2 of 3 clean** | **the feature is unreliable everywhere** and every clean result in this document was luck | crop-and-stitch §6.1's endpoint is reached. Stop geometry work. Escalate |
| **0/3 clean** | as above, more starkly | as above |

**This is the most important 3 renders in the investigation.** It is the difference between "we have a feature that needs a derivation rule" and "we do not have a feature."

### 27.13d My read, stated plainly

I expect **1–2 of 3**, and if that is the result then the honest conclusion is the one crop-and-stitch §6.1 pre-registered before any of this began:

> *"the model prior, not the mask, is the obstacle — and the next lever is a content LoRA or an inpaint-specialized checkpoint, which is a different spec."*

Everything that spec listed as a prerequisite has now been done: resolution fixed (crop-and-stitch, verified), canvas fixed (§18, the one real bug), denoise explored to its ceiling, geometry explored across three rules, prompt explored. **The pre-registered escalation condition is satisfied.**

If §27.13c returns 1–2 of 3: **stop all region-derivation work.** Not pause — stop. A derivation rule cannot fix a sampler that fails on a majority of seeds, and continuing to compare rectangles would be the §25.5 error one final time, at the largest scale yet.

### 27.13e What survives, definitively

Independent of renders, and worth preserving whatever happens next:

- **§18's canvas bug and fix** — a real bug, found, fixed, test-pinned. The single concrete win.
- **§13.2's context-ratio theorem**; **§27.7a's sub-1% anisotropy**; **§23's separation table**; **§27.8's margin/union decomposition and trim sweep** — all arithmetic.
- **§15.1's class restriction** — confirmed by advance numeric prediction.
- **§27.7c's verification checklist** (+ §27.9c's item 0) — reusable, and it caught three false "clean" verdicts.
- **§25.5's working-baseline rule** and **§27.12b's variance rule** — the two process lessons that would have prevented most of this.
- **§17.6 / §24.3 / §27.13b's structural constraint inventory** — no negative prompt, no per-region LoRA control, no region ControlNet. This is the most valuable thing the investigation produced for whoever takes on the content-LoRA spec.

**Nothing about A, B, or C is established, and no derivation rule should ship.** That is the accurate close.

### 27.14 The single-mask design is a real mechanism bug. "Escalate to content LoRA" is retracted.

**Date:** 2026-09-17. base_09 rule B @0.95, 3 new seeds: **0/3 clean** (601 severe boxy distortion; 602 and 603 correctly proportioned but with a **visible seam at the collarbone/chin boundary**). Worse than my stated expectation.

**Two answers, and they point in different directions:**

- **"Stop region-DERIVATION work" HOLDS, and is strengthened.** A previously-"clean" configuration is 0/3. Comparing A/B/C rectangles measures noise. No more bbox-rule comparisons.
- **"Escalate to a content LoRA" is RETRACTED as the next step.** It was one candidate lever for the constraint deficit I diagnosed in §27.13b, and the research surfaces cheaper, more specific ones — including what appears to be an actual bug in the mechanism I have repeatedly called correct.

### 27.14a Confirmed in code: the feathered mask serves two incompatible roles

`agent/workflow_graph.py`, verified at source:

```
line 912:  {"samples": [node_ids[6],0], "mask": [node_ids[5],0]}   # +7  SetLatentNoiseMask
line 941:  {... "mask": [node_ids[5],0]}                            # +13 ImageCompositeMasked
```

**Node `+5` — the feathered, tile-composited mask — feeds both the sampler's noise mask and the paste blend mask.** The crop-and-stitch spec §4.4 called this "the single-mask trick… correct rather than clever."

It is not. In the feather ramp, alpha is applied **twice**:

1. **As a noise mask**, α controls *how much the sampler changes the pixel* → partial denoise.
2. **As a blend mask**, α controls *how much of that change is pasted* → partial blend.

Net transfer in the ramp ≈ **α²**, not α. The community guidance the review loop found — *"feather only at the final composite; feathering at each step compounds"* — describes exactly this, at a different pair of nodes than the sources discuss.

**§4.4's justification was a correct argument to the wrong question.** It established that `composite()` bilinearly resizes the mask to the source's dimensions, so the two uses are *dimensionally* compatible. True, and irrelevant to whether one mask *should* serve both roles.

**Explanatory power — this predicts four separately-observed symptoms:**

| observation | explained by α² |
|---|---|
| `feather=32` made the artifact **sharper**, not softer (§27.6) | wider ramp = wider **partial-denoise** band = more room for the sampler to resolve a truncated element into a coherent object |
| visible seam at `feather=16` (602, 603) | effective ramp is α², far narrower/harsher near the edge than `feather=16` implies → seam survives |
| base_03's artifact sits **in the ramp zone** at the top edge | that is precisely where partial denoise gives partial freedom |
| 601's hard-edged boxy distortion | candidate — consistent with a mis-scaled effective blend |

**`FEATHER-IS-NOT-A-CURE` (§27.6) was right about the symptom and wrong about the cause.** I called it fundamental. It is a consequence of feathering the *noise* mask, which is a fixable design error.

### 27.14b I asserted this file was correct, on insufficient evidence

I said repeatedly that `agent/workflow_graph.py` was correct and its diff should stay at one comment line. My evidence was that **pixel diffs kept landing inside the computed crop rect.**

That verifies **placement**. It says nothing about **blend semantics**. A mask can be in exactly the right place and still apply the wrong alpha curve, and no bounding-box check can see it. That is a real gap in the verification checklist I wrote (§27.7c) — every item tests *where* or *what*, none tests *how much*.

### 27.14c The fix — one extra node per region

Decouple the two masks:

```
+14  MaskComposite  {destination: [+2, 0],      # zero tile mask (reused, fan-out is legal)
                     source:      [+3, 0],      # UNFEATHERED mask-rect SolidMask
                     x: mask_x, y: mask_y, operation: "add"}   -> HARD tile mask
+7   SetLatentNoiseMask  mask: [+14, 0]   (was [+5, 0])
+13  ImageCompositeMasked mask: [+5, 0]   (unchanged — stays feathered)
```

One node, inside the reserved `+14..+19` headroom the crop-and-stitch spec deliberately left. `+2` fans out to two consumers, which ComfyUI permits.

**Design note:** a fully hard noise mask can leave a latent discontinuity. The correct contract is **decoupling, not hardness** — the two feather values must be independent. Start with noise-mask feather `0` and composite feather at the `DetailRegionSpec` value; if a latent edge appears, give the noise mask its own small independent feather. **Do not re-couple them.**

### 27.14d The other four research items, ranked

| # | item | assessment | priority |
|---|---|---|---|
| 5 | Read `ComfyUI-Inpaint-CropAndStitch`'s issue history as a checklist | **Free, and we independently rediscovered bugs they had already fixed.** Strongly endorse. Also: §3.3's revisit trigger for adopting the pack is now arguably live, since §27.11b's hair problem fired §7's mask-path trigger | **1 (free)** |
| 1 | Negative-prompt workarounds (Dynamic Thresholding, VSF arXiv:2508.10931, pseudo-negative) | Directly attacks my own diagnosed root cause (§17.6, §27.13b). **Start with the free version**: antonym rephrasing in our own prompt builder, zero dependencies. The earlier custom-node rejection (§3.2) is weaker here — that was about *reimplementing geometry we own*; this is a **capability we lack and cannot build in arithmetic** | **2** |
| 3 | `target_size` / `crop_padding` underexplored | Both have **never been varied** from defaults. Given three prior instances of "documented setting never used at its recommended value," this is a live candidate — and 602/603 failing **at a boundary** is consistent with either α² or insufficient context | **3** |
| 4 | VTON field moved to mask-free / attention conditioning | Strategically important and **supports the derivation stop**: the field abandoned geometric mask tuning for our exact failure class. But it is a redesign, not a next step. Record as context for any future architecture decision | strategic |

### 27.14e Revised sequence

1. **Free — audit the pack's issue history** against our node chain (resize order, off-by-one stitch shift, and anything else). Checklist, not adoption.
2. **Fix §27.14c's mask decoupling** (backend-dev; `agent/workflow_graph.py` + tests).
3. **Re-run the 3-seed test on base_09 rule B @0.95, unchanged otherwise.** This is now the decisive viability test, and the α² hypothesis predicts a visible improvement — especially on 602/603's seam. **Pre-committed:** if 3/3 clean, the mechanism was the problem and derivation work resumes at n≥3; if still 0/3, the constraint deficit is next (item 1).
4. Free prompt-antonym rephrasing; then evaluate the negative-guidance nodes.
5. `target_size` / `crop_padding` sweep.
6. **Content LoRA / inpaint checkpoint only if 2–5 all fail.** Last resort, not next step.

### 27.14f Credit where it is due

This research changed the conclusion. I was one message from recommending a stop-and-escalate on a feature whose mechanism contains a fixable alpha-compounding bug — and I would have been wrong, because my "the mechanism is sound" claim rested on a check that could not have detected it. **Item 2 in particular is the kind of external cross-check that catches what an internally-consistent investigation cannot.**

### 27.15 The decoupling fix never landed — confirmed by execution, and α² remains untested

**Date:** 2026-09-17. Post-fix renders are **byte-for-byte identical** to pre-fix (max diff = 0, numpy-verified). Independently reproduced by executing `apply_detail_regions()` and dumping the real graph:

```
253 SolidMask       {value: 1.0, ...}                                  # +3  raw rect
254 FeatherMask     {mask: ['253',0], left/top/right/bottom: 26}       # +4
255 MaskComposite   {destination:['252',0], source:['254',0], x:170, y:131, op:'add'}   # +5
264 MaskComposite   {destination:['252',0], source:['254',0], x:170, y:131, op:'add'}   # +14
257 SetLatentNoiseMask  {mask: ['264', 0]}
263 ImageCompositeMasked {mask: ['255', 0]}

noise-mask ancestry: 264 -> 252, 254(FeatherMask), 253
FeatherMask reachable from noise mask?  TRUE
```

**Nodes 264 and 255 have identical input dicts.** `+14` sources `['254', 0]` (FeatherMask) instead of `['253', 0]` (the raw rect). It is a duplicate of `+5`, so `SetLatentNoiseMask` still receives a feathered mask and **nothing was decoupled.** The one-line correction is as diagnosed: `264.inputs.source = ["253", 0]`.

**Nothing about α² can be concluded from this result.** The identical output proves only that the graph did not change. §27.14a's hypothesis is still the leading explanation and still **untested**; §27.14e's sequence is unchanged, with step 2 to be redone.

### 27.15a The verification that should have been mandatory, and now is

`max diff = 0` is the strongest and cheapest check available, and it needs no visual judgment:

> **Any fix that claims to change render behavior must first be validated by output *inequality*. If the output is byte-identical, the fix did not land — stop and find out why before interpreting anything.**

Had this run first, the 3 seeds would never have been spent and the misdiagnosis window would have been minutes. It is now a required step for every behavior-changing fix in this document, alongside §27.7c's checklist.

This is the fourth instance of one pattern: **verify that the thing you changed actually changed.** Canvas size (assumed, never read), α² (placement verified, semantics never checked), the two-variable prompt (one change claimed, two made), and now a fix that produced an identical graph.

### 27.15b Review the constructed artifact, not the source diff

The review approved a trace asserting *"no path from +14 to +4."* The constructed graph has exactly that path. The reviewer verified the **intent described by the diff**; the review loop verified the **artifact the code produces** — by executing the function and dumping the dict — and found the truth.

> **For code whose output is a data structure, review and test the structure, not the code that builds it.** A copy-paste error is invisible in a diff description and obvious in the constructed object.

Framed as a process rule rather than a fault: the trace was a reasonable reading of intent, and intent is not what ships. `apply_detail_regions()` is pure and takes a dict — executing it costs milliseconds and needs no pod, so there is no reason for any future review of this function to rely on reading alone.

### 27.15c The test to add — an invariant, not a wiring equality

A test asserting `264.inputs.source == ["253", 0]` would pin this instance and still be satisfiable by the next copy-paste. Assert the **invariant** instead:

```
Walk the input ancestry of wf[SetLatentNoiseMask].inputs.mask.
Assert no node in that ancestry has class_type == "FeatherMask".
```

Ten lines, pure, no pod — and it is unsatisfiable by a duplicated node def, because any duplicate of `+5` reaches `FeatherMask` by construction. Add the complementary assertion too:

```
Assert wf[SetLatentNoiseMask].inputs.mask != wf[ImageCompositeMasked].inputs.mask
```

Both belong in `tests/test_workflow_graph.py` with docstrings citing §27.14a, and they encode the **design contract** (the noise mask is never feathered; the two masks are distinct) rather than today's node numbers.

Add a third, guarding the design note in §27.14c: **the two feather values must remain independent.** A future "simplification" that re-couples them reintroduces α² silently, and that is precisely the kind of change the `FEATHER-ORDER HAZARD` block already warns against for a neighbouring reason.

### 27.16 α² fix confirmed real — the defect class CONVERGED. Iterate, do not escalate.

**Date:** 2026-09-17. Real fix verified at the node level, **output-inequality check run first** (35% of pixels changed, not 0) per §27.15a, then 3 seeds on base_09 rule B @0.95 with cache cleared.

| seed | pre-fix | post-fix |
|---|---|---|
| 601 | **severe boxy distortion**, barely a chest | boxy distortion **gone**; faint vertical seam near centre chest + oddly-placed hand at bottom frame edge |
| 602 | proportioned, hard collarbone seam | closest to clean; collarbone seam **gone**; subtle line at underboob/rib |
| 603 | visible collarbone seam | hard rectangular edge, vertical seam with **tone discontinuity** |

### 27.16a The signal is the convergence, not the count

Before the fix, four seeds produced four **unrelated** defect kinds: boxy distortion, a duplicate face, starburst nipples, impossible hair — plus fabric drapes on base_03. Heterogeneous.

After the fix, **3 of 3 residual defects are seams**: a vertical line, a rib-area line, a rectangular edge with a tone offset. **Homogeneous.**

That is precisely what removing α² predicts. Feathering the *noise* mask gave the sampler partial freedom anchored to original structure — a generator of arbitrary invented content. Remove it and the content-invention class disappears, leaving only the *blend* problem it was masking. **A single named defect class with known levers is a far better position than heterogeneous failure**, and it is strong independent evidence that §27.14a's diagnosis was correct.

Severity fell on all three seeds and no seed got worse. That is not "the same problem persisting."

### 27.16b My pre-committed table was binary, and that was a mistake

§27.14e offered only "3/3 clean → resume" or "still 0/3 → escalate." It had no row for **"severity reduced, defect class converged,"** which is the most informative outcome available and the one that actually occurred.

This is my own §26.2 rule violated by my own gate: I wrote *"count defects, not renders — a render's verdict is a list of defects, each with its own owner"* and then wrote a binary clean/not-clean threshold that discards exactly that information. **A pass/fail gate on a multi-defect stochastic process throws away the signal.**

Corrected classification, applied here and going forward:

| outcome | meaning |
|---|---|
| defect classes **converge**, severity falls | a real cause was removed; a remaining cause is now **isolated** → iterate on the isolated class |
| defect classes stay **heterogeneous**, severity flat | no cause removed → change axis |
| defect classes converge but severity flat | cause identified, lever wrong → same class, different lever |

### 27.16c Post-fix defect inventory — two classes, two owners

| defect | seeds | class | owner |
|---|---|---|---|
| seam / vertical line / rectangular edge | **3/3** | blend | `feather`, then `crop_padding` for the tone component |
| oddly-placed hand at bottom frame edge | 1/3 | **undescribed content inside the rectangle** (§27.11b) | prompt coverage — base_09's box reaches `y≈0.948`, so a hand is inside the mask and absent from the prompt |

### 27.16d Next test: `feather` at its documented value — and this is the first time it can work

`feather` is still **16**. `agent/models.py`'s own table recommends **24–48** for garment removal. This has been flagged since §20.4 and never tested, and it is the **fourth** instance of a documented setting sitting at a value its own guidance contradicts.

**The earlier "feather=32 made it worse" result (§27.6) is void.** That test ran under α², where a wider feather widened the *partial-denoise* band and gave the sampler more room to invent. With the noise mask decoupled, feather now does only what it is for: soften the composite. **The lever's sign should be inverted back to normal, and that itself is a prediction worth checking.**

> **Run `feather=32`, post-fix, 3 seeds (601/602/603), everything else identical.** Output-inequality check first.

Pre-committed:

| outcome | conclusion |
|---|---|
| seams reduce on all 3 | `feather` is the lever; try 48, then re-assess reliability |
| seams unchanged | `feather` is not it → `crop_padding` next (tone matching) |
| seams **worse** | α² is not fully removed, or re-coupled — re-dump the graph before anything else |

**Then `crop_padding`, specifically for 603's tone discontinuity.** Feather spreads a tone offset over more pixels; it cannot remove one. A tone mismatch means the sampler had insufficient surrounding context to match lighting and skin tone — and `crop_padding` has **never been varied from 0.25** (research item 3). That is the correct lever for that specific component, and it is a different knob from the seam's sharpness.

### 27.16e Escalation stays parked

The constraint-deficit work (negative guidance) and the content-LoRA escalation both **stay parked**. Escalating now would abandon a mechanism that just measurably improved, with two documented levers untried and a defect class freshly isolated. That would be premature in exactly the way §27.14 warned about — and the research pass that prevented it the first time is what makes parking it the right call the second time.

**Region-derivation work remains stopped** (§27.13a). Nothing here reopens the A/B/C question; base_09 rule B is being used as a fixed test harness, not as a shipping decision.

### 27.17 `feather` now works — and it revealed the real defect: the pasted region is SOFTER than the image

**Date:** 2026-09-17. `feather=32`, post-fix, 3 seeds: 601's sharp seam replaced by a **soft/blurred rectangular halo — "an out-of-focus patch in an otherwise sharp photo."** 602 essentially unchanged (already cleanest). 603's hard tone edge reduced, **blurred transition zone remains.**

### 27.17a The transformation is the diagnosis

Hard edge → soft halo, without disappearing, is not an unclassifiable outcome. It means **`feather` is now behaving correctly** (its sign inverted back, as §27.16d predicted) and in doing so it has stopped hiding the actual defect:

> **The pasted region is softer than its surroundings.** At `feather=16` the mismatch shows as a **hard edge**; at `feather=32` the same mismatch shows as a **visible blur gradient**. Feather only chooses *how* the sharpness differential is displayed. It cannot remove one.

So **`feather=48` should be tested only if we want a wider halo.** Prediction, stated so it is falsifiable: **48 will be worse on 601 and 603**, for the same reason 32 was different-but-not-better. **Do not spend renders on it.**

And `crop_padding` is the **tone/lighting** lever, not the sharpness lever. 603 has a genuine tone component, so it stays on the list — but blur is now the dominant residual, and `crop_padding` does not address blur.

### 27.17b Measured: this region has never received any upscale at all

base_09 rule B, grown rect `343×662`, crop `513×872`:

| `target_size` | tile | **upscale** | downscale back |
|---|---|---|---|
| **1024 (current)** | 608×1024 | **1.19×** | 0.84× |
| 1536 | 912×1536 | **1.78×** | 0.56× |
| 2048 | 1216×2048 | **2.37×** | 0.42× |

**At `target_size=1024` this region gets a 1.19× upscale — essentially none.** The crop's long edge (872) is already near the target (1024), so the tile barely exceeds native size.

**This region has been sampled at near-native resolution for the entire investigation.** That is precisely the Phase-2 condition the crop-and-stitch refinement exists to fix (§2.2: masking a region and sampling it at its own scale starves it of effective resolution) — and on this pose it was **never actually escaped**, because the box is large enough to saturate `target_size`.

The blur follows mechanically: `1.19×` lanczos up, `0.84×` area down, plus a VAE encode/decode round trip, is a **net low-pass with no resolution gain to offset it.** At `1536`, content is generated at `1.78×` and downsampled `0.56×` — supersample-then-downscale, which yields a *sharper* result than native. That is the mechanism that should close the sharpness differential.

### 27.17c Next test — and the pre-commit uses §27.16b's corrected classification

> **`target_size=1536`, `feather=32`, post-fix, same 3 seeds.** Output-inequality check first. Watch VRAM (the spec's §8.3 flagged 2048 as the ceiling to approach carefully; 1536 is the safe first step).

| outcome | conclusion |
|---|---|
| halo/blur **reduces** on 601 and 603 | `target_size` is the lever. Consider 2048 if VRAM allows; then re-assess reliability at n≥3 |
| **unchanged** | the sharpness differential is VAE-inherent, not resolution-driven. Levers then are a post-composite sharpening pass or accepting it — and `crop_padding` for 603's tone component |
| **worse** (soft/mushy detail) | past the interpolation/information boundary — `MAX_REGION_UPSCALE`'s rationale biting. Back off to 1280 |

Once the blur class resolves, revisit `feather` **downward** as well as up: with a sharp region, `16` may already be correct and the documented 24–48 range may be advice for a regime we are no longer in.

### 27.17d The pattern, now at five instances, and worth stating as the investigation's real finding

| setting | documented / sensible value | value actually used in every render |
|---|---|---|
| `denoise` | 0.65–0.85 (table) — **measured working ≈0.95** | 0.85, then 0.9 |
| `feather` | 24–48 (table) | **16** |
| `target_size` | — | **1024, giving 1.19× on this region** |
| `crop_padding` | — | **0.25, never varied** |
| prompt coverage | must describe the whole rectangle (§27.11b) | garment only |

**Five configuration knobs, none of them ever swept.** Meanwhile §13–§27 spent roughly twenty-five sections and dozens of renders tuning **bbox geometry — the one parameter that had already been carefully designed and specified.**

> **We tuned the parameter that was already well-specified and never examined the four that had never been looked at.**

That is the honest summary of this investigation, it is a straightforward instance of §25.5's working-baseline rule (nothing had a working baseline because the configuration was never established), and it is the thing to carry into any future feature work here: **sweep the configuration surface before optimising any single component of it.**

### 27.18 `target_size` confirmed — now establish the noise floor, on HELD-OUT seeds

**Date:** 2026-09-17. `target_size=1536` + `feather=32`, post-mask-fix: **601** blur halo almost gone (faint residual softness where hand meets chin); **602** fully clean; **603** fully clean. Matches §27.17c's predicted outcome. **`target_size` is a real, major lever**, and the blur class is closed or nearly so.

Working configuration, first in this document's history:

```
mask decoupled (§27.14c)  +  denoise 0.95  +  feather 32  +  target_size 1536
```

### 27.18a Answer: reliability read, not 2048 — and the reason is the master lesson

**Comparing 1536 against 2048 at n=3 would repeat this investigation's central error one more time.** You cannot compare two configurations without knowing the noise floor, and **we still have no reliability number for any configuration.** That is the single largest remaining gap, and it gates every further comparison.

`2048` is **parked**, on four grounds:

1. **Diminishing returns on the same axis.** The decisive jump was escaping ~1.0× (1.19 → 1.78). 1.78 → 2.37 is a smaller marginal move.
2. **601's residual is probably a different class.** "Faint softness where her hand meets her chin" is localized at a *body-part occlusion boundary*, not a general blur. More upscale likely will not touch it.
3. **VRAM.** A 1216×2048 tile approaches the ceiling §8.3 flagged. 1536 is the safe operating point.
4. It cannot be evaluated until there is a noise floor to evaluate it against.

### 27.18b The reliability read must use FRESH seeds — 601/602/603 are the training set

This is the correction to the proposed plan, and it matters:

**`feather=32` and `target_size=1536` were both selected on the basis of their performance on 601/602/603.** Those three seeds are the **panel we tuned against.** Including them in a reliability estimate is optimistic by construction — the §15.4 held-out rule, which this document has already had to learn twice.

> **Run 8 FRESH, previously-unused seeds** at the full corrected configuration. Do **not** reuse 601/602/603, and do **not** fold the existing 3 results into the tally.
>
> **Keep 601/602/603 as the permanent regression panel** for future *configuration comparisons* — a fixed paired panel is exactly right for comparing configs and exactly wrong for estimating a rate.

**Record a defect inventory per render, not pass/fail** (§26.2): each render yields a *list* of defects with suspected owners. A `6/8` result then tells us *which class* remains, which a bare count destroys. Verification uses the full §27.7c checklist including **item 0** (present in the base image?) and **item 3** (proportions), plus the **mandatory pixel-diff** (§27.15a) — three "clean" verdicts have already been overturned in this document by items 3 and 4.

**Pre-committed thresholds:**

| result | conclusion | action |
|---|---|---|
| **≥7/8 clean** | reliable | lock the configuration; resume derivation work (A/B/C) at n≥3 against this baseline |
| **5–6/8** | usable with reroll, one residual class | attack the dominant class in the inventory; do not re-open derivation yet |
| **≤4/8** | not reliable | back to the constraint deficit (§27.14d item 1: negative guidance) |

### 27.18c Scope caveat, stated now so the number is not over-read

This will be a reliability estimate for **one pose, one character, one configuration.** base_09 is a single pose on persona_2.

pose2 and pose3 (persona_1) were called clean at n=1 under the **pre-fix, `feather=16`, `target_size=1024`** configuration — those verdicts are void (§27.13a, and the mask bug affected every render). **The corrected configuration has never been run on persona_1 at all.**

So the sequence is: **noise floor on one pose → then breadth across poses and characters → only then derivation comparisons.** Breadth before a noise floor would be comparing poses without knowing the variance, which is the same error again.

### 27.18d What this result means for the escalation question

The content-LoRA / inpaint-checkpoint escalation (§27.13d) and the negative-guidance work (§27.14d item 1) both **stay parked, and are now looking considerably less likely to be needed.** The failure that triggered the escalation discussion — 0/4 clean with four unrelated defect classes — has been walked back to 2/3 clean with one minor residual, by **three mechanism-and-configuration fixes and zero changes to region derivation:**

| fix | source |
|---|---|
| staged-flow canvas mismatch | §18 — a real bug in `agent/image.py` |
| α² mask coupling | §27.14a — a real design flaw in `agent/workflow_graph.py`, found via external research |
| `denoise` / `feather` / `target_size` at values their own documentation implied | §27.17d — never swept |

**None of it was the bbox rule.** §27.17d's summary holds and is now demonstrated rather than argued.

### 27.19 7/8 on held-out seeds — configuration LOCKED

**Date:** 2026-09-17. Eight fresh seeds (701–708), full corrected configuration, full checklist:

- **7 clean.**
- **703: garment not removed** — a known content/prior class, not a seam, proportion, boundary or blur defect.

This lands in §27.18b's `≥7/8` row. **Locked:**

```
mask decoupled (§27.14c) · denoise 0.95 · feather 32 · target_size 1536 · crop_padding 0.25
scope: base_09 / persona_2 / this pose
```

### 27.19a The inventory gives a sharper read than the count — separate the two reliabilities

This is why §26.2 asked for defect lists rather than pass/fail:

| reliability | result | owner |
|---|---|---|
| **Mechanism** (seams, proportions, boundaries, blur, tone) | **8/8** | crop-and-stitch + configuration — **no defects of any mechanism class** |
| **Content** (garment actually removed) | **7/8** | model prior — known lever (`denoise`, prompt, ultimately a content LoRA) |

**The mechanism work is done on this pose.** The single residual is the one failure class this document identified early, has a known escalation path for, and was never claimed to be solved. That is a materially better position than "7/8" alone conveys.

### 27.19b Confidence honesty — and why the decision is robust to it

7/8 is a point estimate of 87.5%; the binomial 95% interval runs roughly **47%–100%**. The true rate could be near one-in-two. **Stating that so the number is not over-read.**

The decision survives it: this is a hand-run batch pipeline where the operator can reroll. At 87% it is comfortable; at 50% it is one reroll per keeper — annoying but usable. **Both ends of the interval support "usable with occasional reroll,"** so the lock does not depend on resolving the uncertainty. Revisit only if breadth testing suggests the rate is lower than ~50%.

### 27.19c The 601/602/603 panel — no re-run needed, the baseline already exists

Those three were **already run at exactly this configuration** — §27.18's `feather=32` + `target_size=1536` post-fix result. Their recorded baseline is **602 clean, 603 clean, 601 faint residual softness at the hand/chin boundary.**

Record that as the **permanent regression reference** for future configuration changes. It is a *paired panel* for comparisons, explicitly **not** part of any reliability tally (§27.18b). Three renders saved.

### 27.19d Documentation fix — and express the lever as a RATIO, not an absolute

`agent/models.py`'s `DetailRegionSpec` recommendation table says garment removal wants `denoise 0.65–0.85`, `feather 24–48`, `grow_mask_by 8–16`. With 8 held-out seeds plus everything in §24–§27 this is now enough evidence to correct it:

- `denoise` → **~0.95** for garment removal, noting it is **LoRA-dependent** (§24.3: a clothed-training-set identity LoRA at full strength, with no per-region override, is why the threshold sits this high).
- `feather` → **32** measured good at this upscale; and note the **sign depends on the mask being decoupled** (§27.14a) — pre-fix, raising feather made things worse.
- **`target_size` must be expressed as an upscale ratio, not an absolute.** This is the real finding and `1536` is not it:

> **What matters is `tile / crop`, not `target_size`.** On base_09 the crop's long edge is 872, so `target_size=1024` yielded **1.19× — effectively no upscale** (§27.17b) and the region was sampled at native resolution, the exact Phase-2 starvation the crop-and-stitch refinement exists to prevent. `1536` gave **1.78×** and closed the blur class. A *small* region at `target_size=1024` may already get 3× and be fine.
>
> **Guidance: ensure ≥ ~1.75× upscale.** Set `target_size ≈ 1.75 × max(crop_w, crop_h)`, capped by `MAX_REGION_UPSCALE` and VRAM. A large box saturates `target_size` and silently loses the entire benefit of the mechanism — with no error and no visible symptom except a soft patch.

That last sentence is the operationally dangerous case and deserves its own greppable hazard line: **`UPSCALE-SATURATION HAZARD`**.

### 27.19e Next: breadth, and lead with the pose most likely to fail

Per §27.18c the order is **noise floor → breadth → derivation.** Floor is done.

Breadth, n≥3 per pose, corrected configuration, priority by information value:

1. **base_03 first.** Historically the hardest pose — the shoulder artifact appeared under *every* earlier configuration. **Falsifiable prediction: the α² fix should clear it**, because that artifact sat in the partial-denoise ramp zone (§27.14a). If it clears, the entire §26–§27.12 shoulder-artifact saga resolves to the mask-coupling bug, and the garment-noun and clause-order hypotheses are conclusively closed as the noise they were shown to be.
2. **pose2 (persona_1)** — different character, and the pose that discriminated the derivation rules. Its old "clean" verdict is void (pre-fix config).
3. **pose3 (persona_1)** — same.

**Derivation work (A/B/C) stays stopped until breadth completes**, and when it resumes it must use the paired-panel method at n≥3 with separation statistics stated in advance (§21.5, §23.3).

### 27.5 In-flight work — both endorsed, unchanged

The base_03 artifact dump (§26.4) and `feather=32` (§26.5) remain worth running and are independent of §27.4. Note that `feather` now joins `denoise` as a **second documented setting that was never used at its recommended value** — worth checking whether any other `DetailRegionSpec` field has been sitting at a default that the docstring's own guidance contradicts.
