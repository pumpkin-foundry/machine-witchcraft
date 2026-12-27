# Spec: Crop-and-Stitch Detail Regions — Level 3 of a Unified Refinement Architecture

**Date:** 2026-09-16
**Author:** code-architect
**Status:** Approved for implementation (pending backend-dev feasibility sign-off per Feature-tier process, and pending the live `/object_info` confirmation in §9.1)

**Amends:** `docs/superpowers/specs/2026-09-16-flux-detail-region-inpaint-phase2.md`. This document **supersedes Phase 2 §2.5 (pixel-space chaining), §4.3 (the 10-node allocation table), and §4.5's node-9 rewire detail**. Everything else in Phase 2 — §2.1 (hand-authored bbox, CLIPSeg stays dead), §2.3 (`VAEEncode` + `SetLatentNoiseMask`, never `VAEEncodeForInpaint`), §2.4 (`grow_mask_by` as arithmetic; feather *before* composite), §2.6 (`cfg` → `FluxGuidance`, KSampler `cfg=1.0`), §2.7 (negative wired to node `40`), §2.8 (region seeds), §4.1 (ordering contract), §4.4 (CLIP source resolution), §4.6 (error contracts), and **§5 in full (the FaceDetailer invariant)** — survives unchanged and is re-affirmed here.

**Does NOT amend:** `docs/superpowers/specs/2026-09-16-flux-pose-derived-detail-regions.md` (Phase 3). `agent/pose_regions.py`, the MediaPipe derivation logic, `apply_base_image()`, and the staged two-pass `base_image` flow are untouched by this document. One Phase 3 item is *referenced* but explicitly left to its own spec: the `derive_hip_region()` "garment mode" (§6.3).

**Depends on:** Phase 1 (ControlNet, `200-219`) — merged. Phase 2 (`250-299`) — merged. Phase 3 (`220-229`, `agent/pose_regions.py`) — merged.

**Namespace change claimed by this document:** the detail-region range widens from `250-299` to **`250-349`**, stride **20** per region, max 5 regions. Verified free: the largest template-owned id in both `configs/flux_api.json` and `configs/flux_api_pod.json` is `44`, and nothing in `agent/`, `witchcraft.py`, or `generate_from_json.py` injects anything in `300-349`.

---

## 1. The unified multi-level refinement architecture

This is the framing, not an implementation detail. Read this section before §4.

Machine Witchcraft's image pipeline is **one architecture with three levels of refinement**, each operating at a different scale, each with the same job: spend the model's limited effective resolution where the detail actually needs to change.

| Level | What it refines | Mechanism | Node ids | Status |
|---|---|---|---|---|
| **1 — Base** | The whole frame: composition, pose, identity | Full-canvas generation. ControlNet-pinned pose (`ControlNetApplyAdvanced`, Phase 1) + the LoRA stack (`apply_loras`) + `BasicGuider`/`SamplerCustomAdvanced` at `spec.width × spec.height` | `0-99` template, `100-199` LoRA, `200-219` ControlNet | Shipped, correct |
| **2 — Face and hand** | Two small, high-salience regions the base pass always under-resolves | `FaceDetailer` (Impact-Pack, nodes `43`/`44`): YOLO-detect a bbox → **crop** it out → **upscale** to `guide_size=512` (capped at `max_size=1024`) → **sample** the tile → **paste back** with `feather=5` | `43`, `44` (template-owned) | Shipped, correct, **unchanged by this document** |
| **3 — Detail regions** | Operator-designated rectangles: clothing today, tattoos/decoration next | Phase 2: mask a rectangle *inside the full-canvas latent* and sample it there, at native canvas resolution | `250-299` | **Shipped, wrong — this is what is being fixed** |

Level 2 has been in this repo since before any of the three prior phases, and it works. The reason it works is stated in its own parameters: `guide_size`/`max_size` are a **crop → upscale → sample → paste** pipeline. A 180px face in a 768×1152 frame is resampled as a ~512px tile, giving that face roughly 8× the pixel budget the base pass gave it.

Level 3 was built without that technique. It masks a rectangle within the full-canvas latent and samples it in place, so a 220×330px torso region is denoised at 220×330 — the region gets exactly the share of the model's effective resolution that its fraction of the canvas earns it, which for garment texture and strap geometry is not enough (§2).

**The correction is one sentence: Level 3 must use the same crop → upscale → sample → paste pattern Level 2 already proves works in this repo.** This is not a new concept being introduced; it is an existing, locally-validated concept being applied consistently. After this change, both refinement levels share one shape, and the only difference between them is how the bbox is obtained (YOLO detection at Level 2, operator/pose-derivation at Level 3).

Anyone reading `agent/workflow_graph.py` after this change should be able to say: *there are three levels; level 1 makes the frame; levels 2 and 3 both crop, upscale, sample, and paste; level 3's boxes come from a human or from `pose_regions.py`.*

---

## 2. The observed failure, and its root cause

### 2.1 What was observed on live test renders

Not hypothetical. Real renders, 768×1152 canvas, torso region ≈ 220×330px, Phase 2's `apply_detail_regions()` chain:

1. **Incomplete clothing removal at `denoise=1.0`.** Full denoise inside the mask, and the garment was still partially present in the output.
2. **A persistent fringe/tassel artifact** where a garment strap's edge fell *inside* the mask boundary. Counter-intuitively, **widening the box made the artifact more visible, not less.**
3. **A hip/pelvis region that produced literally zero visible change** at every denoise tested (0.75 → 1.0). The derived region was anatomically correct; the loosely-draping skirt's visible extent was several times larger than the pelvis rectangle. Widening the box far enough to cover the garment risked crossing a raised limb — the exact distortion Phase 3 exists to prevent.

### 2.2 Root cause of (1) and (2): effective resolution starvation

The standard community technique for this exact class of problem is **"inpaint crop and stitch"**: crop the masked region plus a padding ring out of the full image onto its own canvas, optionally upscale that canvas, run the sampler on **only that tile**, then stitch the result back into the original with a blended edge.

The reasoning is mechanical, not folklore. A diffusion model's denoising capacity is distributed across the latent it is given. Masking a 220×330 rectangle inside a 768×1152 latent asks the model to resolve garment fabric, a strap's specular edge, and skin texture using ~8% of the latent's tokens — while the other 92% of its attention is spent reproducing pixels that are frozen by the noise mask. Crop the same rectangle to a 683×1024 tile and the identical region now owns 100% of a larger token budget: roughly a **10× increase in tokens covering the same subject matter.**

- **Failure (1) follows directly.** At `denoise=1.0` the model must invent bare skin over an area whose local structure it can barely see. It reconstructs *something plausible at that resolution*, which at 8% token share often means "a smoothed version of what was there" — garment included.
- **Failure (2) follows too, and explains the counter-intuitive part.** A strap edge sitting inside the mask is a thin, high-frequency feature. The sampler has to either resolve it away completely or reconstruct it coherently; at low effective resolution it does neither and leaves a fringe. **Widening the box made it worse because widening does not add resolution — it *dilutes* it.** A wider rectangle inside a fixed-size latent means the same total token budget covers more area, so every feature in it, including the strap, gets *less*. Under crop-and-stitch the relationship inverts: widening the box widens the crop, and the crop is re-upscaled to the same target tile size, so a wider box costs almost no effective resolution. That inversion is itself strong evidence that resolution, not mask geometry, is the binding constraint for failures (1) and (2).

### 2.3 This is exactly what Level 2 already does

`FaceDetailer` nodes `43`/`44` in both templates carry `guide_size: 512`, `guide_size_for: true`, `max_size: 1024`, `bbox_dilation: 6`/`4`, `feather: 5`. Those parameters *are* crop/upscale/sample/paste with padding and edge blending. The repo has been running this pattern successfully on every render for longer than any of the three phases have existed.

So the fix is not importing a foreign idea. It is making the custom Level 3 mechanism consistent with the built-in Level 2 mechanism that already demonstrably works on this pod, with this checkpoint, with this LoRA stack.

### 2.4 Root cause of (3) is different, and crop-and-stitch does not touch it

Failure (3) is **not** a resolution problem and must not be filed as one. A mask that does not cover the garment's pixels cannot remove the garment no matter how many tokens the sampler spends inside it. Zero visible change at `denoise=1.0` is the signature of *the masked area containing no garment*, not of the masked area being under-resolved.

This is a **coverage** problem, and its fix is a wider, differently-shaped derived region — Phase 3's `derive_hip_region()` "garment mode". See §6.3. Do not let the crop-and-stitch work absorb it; a change that "kind of" addresses both will make it impossible to tell which fix did what.

---

## 3. Design decision: build it from core nodes, do not adopt the community pack

### 3.1 What the community pack actually is (inspected, not assumed)

`github.com/lquesada/ComfyUI-Inpaint-CropAndStitch` was cloned and read at commit `00d4776` (2026-09-07). It exports exactly two nodes:

| Class | Inputs | Outputs |
|---|---|---|
| `InpaintCropImproved` | ~30 **required** inputs (`image`, `downscale_algorithm`, `upscale_algorithm`, `preresize`, `preresize_mode`, `preresize_min_width/height`, `preresize_max_width/height`, `mask_fill_holes`, `mask_expand_pixels`, `mask_invert`, `mask_blend_pixels`, `mask_hipass_filter`, `extend_for_outpainting`, `extend_{up,down,left,right}_factor`, `context_from_mask_extend_factor`, `output_resize_to_target_size`, `output_target_width/height`, `output_padding`, `device_mode`) plus optional `mask`, `optional_context_mask` | `STITCHER`, `cropped_image` (IMAGE), `cropped_mask` (MASK) |
| `InpaintStitchImproved` | `stitcher: STITCHER`, `inpainted_image: IMAGE` | `image` (IMAGE) |

It is a good, well-maintained implementation of exactly the pattern described in §2.2, and in a GUI workflow it would be the obvious choice.

### 3.2 Decision: **custom, from ComfyUI core nodes.** Rationale

1. **The pack's central value-add is work we do not need and would rather not delegate.** `InpaintCropImproved` exists to derive a crop rectangle *from an arbitrary mask* — fill holes, hi-pass filter, expand, then compute a context box with `context_from_mask_extend_factor`. Our mask is an axis-aligned rectangle whose integer pixel coordinates are already computed in pure Python by `_region_rect()` and directly unit-tested. Adopting the pack moves that geometry out of a tested function and into an opaque node whose output we can only observe by running ComfyUI on a GPU. That is a strict downgrade in testability for a codebase whose entire graph layer is built around "geometry is pure arithmetic, testable with no pod" (Phase 2 §2.4a, §4.2).
2. **Custom-node dependencies are the most fragile thing on an ephemeral pod.** CLAUDE.md is explicit that the pod drops frequently and gets rebuilt. Phase 1 already made ComfyUI-KJNodes a hard runtime dependency of the pose path, and Phase 2 §2.9 deliberately paid extra to avoid a second one ("a phase that survives a bare ComfyUI install is worth more than one that does not"). Adopting this pack would make **Level 3 unavailable on a freshly-provisioned pod** until someone remembers to install it. Every node in the design below is ComfyUI core.
3. **~30 required inputs we would have to inject blind.** In API-format graphs every required input must be present with a literal value. We would be hardcoding 30 literals transcribed from a source file, against a schema we cannot verify against a live pod today (§9.1). Fourteen core nodes with 2-10 well-understood inputs each is a *smaller* correctness surface, not a larger one.
4. **Demonstrated schema churn, and an opaque handoff type.** The pack's own history renamed `InpaintCrop`/`InpaintStitch` to `InpaintCropImproved`/`InpaintStitchImproved`. The `STITCHER` type is an opaque dict; `InpaintStitchImproved` validates ten required keys at execution time and raises if any are missing. A version bump that renames a key surfaces as a sample-time error on a paid pod, not as a submit-time rejection.
5. **The blend math we would be writing ourselves is three lines, and ComfyUI core already does the hard part.** Read from `comfy_extras/nodes_mask.py`: `composite()` bilinearly resizes the supplied mask to the **source's** dimensions before compositing. That single property (§4.4) lets one mask chain serve both the noise mask and the paste blend, which is what keeps this design at 14 nodes instead of 18.

### 3.3 The honest cost, and the revisit trigger

Custom costs ~14 injected nodes per region versus ~3, and we own the geometry bugs. That is accepted because the geometry is exactly the part this repo has decided to own everywhere else.

**Revisit and adopt the pack if either becomes true:**
- Non-rectangular or segmentation-derived masks enter scope (Phase 2 §1.3 currently forbids this) — then mask→bbox derivation becomes real work and the pack does it well.
- Outpainting / canvas extension enters scope — `extend_for_outpainting` is a genuine feature we would otherwise have to build.

Neither is true today. Record this trigger in the module docstring so the next person does not re-litigate it from scratch.

---

## 4. The mechanism

### 4.1 Per-region pipeline, in words

For each region *k*, given the source full-canvas image `SRC` (region 0 reads node `9`'s current `images`; region *k*>0 reads region *k*−1's output — **unchanged from Phase 2 §4.5**):

1. Compute the **grown rect** `(gx, gy, gw, gh)` — this is exactly today's `_region_rect(bbox, width, height, grow_mask_by)`, unchanged.
2. Compute the **crop rect** `(cx, cy, cw, ch)` — the grown rect expanded by a context ring of `crop_padding × gw` horizontally and `crop_padding × gh` vertically per side, clamped to the canvas.
3. Compute the **tile size** `(sw, sh)` — the crop rect scaled up so its long edge approaches `target_size`, snapped up to a multiple of 16, never smaller than the crop itself, never more than `MAX_REGION_UPSCALE` (4.0) times it.
4. `ImageCrop` the crop rect out of `SRC`; `ImageScale` it up to `sw × sh`.
5. Build the region mask **in tile coordinates**: an `sw × sh` zero `SolidMask`, a `mw × mh` one `SolidMask`, `FeatherMask` on the region-sized mask (feather scaled into tile space), `MaskComposite` at the mask rect's tile-space origin. **Feather before composite — Phase 2 §2.4b's FEATHER-ORDER HAZARD is unchanged and still load-bearing.**
6. `VAEEncode` the upscaled tile → `SetLatentNoiseMask` with that mask → `KSampler` → `VAEDecode`. All sampler wiring (model from `["30", 0]`, CLIP from node `6`, `FluxGuidance` from `region.cfg`, `KSampler.cfg = 1.0`, negative `["40", 0]`, seed `(seed + 1 + k) % 2**64`) is **unchanged from Phase 2.**
7. `ImageScale` the sampled tile back down to `cw × ch`.
8. `ImageCompositeMasked(destination=SRC, source=<downscaled tile>, x=cx, y=cy, mask=<the tile-space mask from step 5>, resize_source=false)` → a full-canvas image identical to `SRC` everywhere except inside the crop rect, where it is blended by the feathered mask.

Region *k*'s output is the `ImageCompositeMasked` at offset `+13`, and that is what region *k*+1 (or the final `_patch(wf, "9", "images", ...)`) reads.

### 4.2 Three properties this buys beyond the resolution fix

- **Pixels outside the crop rect are now bit-exact.** `composite()` writes only `destination[..., top:bottom, left:right]`. Phase 2 §2.5's accepted "VAE round-trip drift compounds across the entire frame" cost **disappears**: there is no longer a full-frame encode/decode per region. The 5-region cap's *drift* justification is gone; its *cost* justification (one extra sampler pass per region, §8.3) remains and the cap stays.
- **Within the crop rect, unmasked pixels are also exact**, because `composite()` blends `mask * source + (1 - mask) * destination` and the padding ring has `mask == 0`. The ring is pure context: it informs the sampler and is then discarded.
- **Widening a box is now nearly free in resolution terms** (§2.2). This changes the operator's tuning intuition and must be stated in the docstring, because Phase 2 trained the opposite reflex.

### 4.3 Geometry — pure integer arithmetic, the most test-worthy part

A new module-private helper beside `_region_rect()`, following its style exactly (pure, no graph, directly unit-testable):

```python
MAX_REGION_UPSCALE = 4.0
_TILE_MULTIPLE = 16


def _region_crop_geometry(
    rect: tuple[int, int, int, int],   # (gx, gy, gw, gh) from _region_rect()
    width: int,
    height: int,
    crop_padding: float,
    target_size: int,
    feather: int,
) -> _RegionCrop
```

returning a frozen dataclass (or a `NamedTuple`) with exactly these fields, all `int`:

```
crop_x, crop_y, crop_w, crop_h     # the ImageCrop rect, canvas coordinates
tile_w, tile_h                     # the sampled tile size
mask_x, mask_y, mask_w, mask_h     # the grown rect, expressed in TILE coordinates
feather_x, feather_y               # the feather ramp, in TILE pixels, per axis
```

The arithmetic, stated so the coder does not have to infer it:

```
# 1. crop rect: context ring, per-axis, from the grown rect's own size
pad_x = floor(crop_padding * gw)
pad_y = floor(crop_padding * gh)
cx = max(0, gx - pad_x)
cy = max(0, gy - pad_y)
cx1 = min(width,  gx + gw + pad_x)
cy1 = min(height, gy + gh + pad_y)
cw = cx1 - cx                      # >= gw >= 1, by construction
ch = cy1 - cy

# 2. tile size
scale = target_size / max(cw, ch)
scale = min(max(scale, 1.0), MAX_REGION_UPSCALE)
sw = _snap_up(round(cw * scale), _TILE_MULTIPLE)
sh = _snap_up(round(ch * scale), _TILE_MULTIPLE)

# 3. mask rect in tile space -- SEPARATE per-axis scales, because snapping
#    perturbs the two axes independently
fx_scale = sw / cw
fy_scale = sh / ch
mx = round((gx - cx) * fx_scale)
my = round((gy - cy) * fy_scale)
mw = max(1, round(gw * fx_scale))
mh = max(1, round(gh * fy_scale))
mx = max(0, min(mx, sw - 1));  mw = max(1, min(mw, sw - mx))
my = max(0, min(my, sh - 1));  mh = max(1, min(mh, sh - my))

# 4. feather in tile pixels, clamped so an opaque core always survives
fx = min(round(feather * fx_scale), max(0, (mw - 1) // 2))
fy = min(round(feather * fy_scale), max(0, (mh - 1) // 2))
```

Notes, each of which is a test case:

- **`feather` keeps its existing meaning: canvas pixels.** It is scaled into tile space here so an operator's `feather=32` produces the same visual ramp width after the round trip. Existing job configs therefore need no feather retuning. **Do not "simplify" by passing `region.feather` straight to the tile-space `FeatherMask`** — that would silently shrink every feather by the upscale factor.
- **Per-axis scales, never one shared scale.** After snapping to 16, `sw/cw` and `sh/ch` differ. Using a single scale mislocates the mask by up to 15 tile-pixels on the short axis. This is the single most likely arithmetic bug in the change.
- **`scale` is clamped below at 1.0**: a region whose crop already exceeds `target_size` is sampled at its native crop size, never downscaled. This guarantees **crop-and-stitch never samples any region at lower resolution than Phase 2 did** — the change is a strict improvement or a no-op, never a regression.
- **`scale` is clamped above at `MAX_REGION_UPSCALE = 4.0`**, a constant and deliberately **not** a spec field. Beyond roughly 4× the tile is interpolation rather than information, and the sampler starts hallucinating detail out of a blurry upscale. 4.0 is chosen to match Level 2's own effective ratio: a typical 128-200px detected face dilated by `bbox_dilation` and resampled to `guide_size=512` lands at ~2.5-4×. Using the number Level 2 already validates is the point of §1.
- **Snap *up* to a multiple of 16, not to the nearest.** 8 is the VAE's spatial downscale; Flux's 2×2 patchification wants the latent's dims even, i.e. 16 in pixel space. Snapping up never shrinks the tile. 32 (the community pack's default) costs more pixels for no additional safety.
- The clamps guarantee `1 <= mw <= sw`, `1 <= mh <= sh`, `mx, my >= 0`, satisfying `SolidMask`'s live `min: 1` and `MaskComposite`'s live `min: 0` bounds. No degenerate tile can reach ComfyUI.

### 4.4 The single-mask trick, and why it is correct rather than clever

The mask is built **once**, at tile scale, and used **twice**: as `SetLatentNoiseMask`'s mask (tile-scale latent — dimensions agree) and as `ImageCompositeMasked`'s mask (source is the `cw × ch` downscaled tile — dimensions do **not** agree).

The second use is correct because of a verified property of ComfyUI core, read from `comfy_extras/nodes_mask.py`:

```python
mask = torch.nn.functional.interpolate(
    mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])),
    size=(source.shape[-2], source.shape[-1]), mode="bilinear")
```

`composite()` bilinearly resizes the mask to the source's size. Our tile mask and the downscaled tile are the same rectangle at two scales, so the interpolated mask lands on the same geometry; the only effect is a sub-pixel resample of a ramp that is already soft by construction.

**`resize_source` must be `false`.** The same function, when `resize_source` is true, interpolates the *source* to the **destination's** size — and our destination is the full canvas. Setting it true would blow the tile up to 768×1152 and paste it over everything. This is a one-boolean catastrophic failure and deserves its own assertion (§7.2).

### 4.5 Node allocation — 14 ids per region, stride 20, range `250-349`

Region *k* (0-indexed) occupies `base = 250 + 20 * k`: `250-269`, `270-289`, `290-309`, `310-329`, `330-349`. Offsets `+14..+19` are **deliberately left free** — Phase 2's "all ten slots used, there is no spare" made every future addition a re-plan, and a 30% headroom margin is cheap.

Let `SRC` = region *k*'s pixel source, `CLIP` = the node-`6`-resolved CLIP ref (Phase 2 §4.4, unchanged), and `N(i)` = `str(base + i)`.

| offset | id (k=0) | `class_type` | `inputs` |
|---|---|---|---|
| +0 | `250` | `ImageCrop` | `{"image": SRC, "width": crop_w, "height": crop_h, "x": crop_x, "y": crop_y}` |
| +1 | `251` | `ImageScale` | `{"image": [N(0), 0], "upscale_method": "lanczos", "width": tile_w, "height": tile_h, "crop": "disabled"}` |
| +2 | `252` | `SolidMask` | `{"value": 0.0, "width": tile_w, "height": tile_h}` |
| +3 | `253` | `SolidMask` | `{"value": 1.0, "width": mask_w, "height": mask_h}` |
| +4 | `254` | `FeatherMask` | `{"mask": [N(3), 0], "left": feather_x, "top": feather_y, "right": feather_x, "bottom": feather_y}` |
| +5 | `255` | `MaskComposite` | `{"destination": [N(2), 0], "source": [N(4), 0], "x": mask_x, "y": mask_y, "operation": "add"}` |
| +6 | `256` | `VAEEncode` | `{"pixels": [N(1), 0], "vae": ["10", 0]}` |
| +7 | `257` | `SetLatentNoiseMask` | `{"samples": [N(6), 0], "mask": [N(5), 0]}` |
| +8 | `258` | `CLIPTextEncode` | `{"text": region.text, "clip": list(CLIP)}` |
| +9 | `259` | `FluxGuidance` | `{"conditioning": [N(8), 0], "guidance": region.cfg}` |
| +10 | `260` | `KSampler` | `{"model": ["30", 0], "seed": (seed + 1 + k) % 2**64, "steps": region.steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": [N(9), 0], "negative": ["40", 0], "latent_image": [N(7), 0], "denoise": region.denoise}` |
| +11 | `261` | `VAEDecode` | `{"samples": [N(10), 0], "vae": ["10", 0]}` |
| +12 | `262` | `ImageScale` | `{"image": [N(11), 0], "upscale_method": "area", "width": crop_w, "height": crop_h, "crop": "disabled"}` |
| +13 | `263` | `ImageCompositeMasked` | `{"destination": SRC, "source": [N(12), 0], "x": crop_x, "y": crop_y, "resize_source": False, "mask": [N(5), 0]}` |
| +14..+19 | `264-269` | — | free |

Notes:

- **`SRC` appears twice** — on `+0` (what gets cropped) and on `+13` (what gets pasted into). Both must be **independent list copies**, not the same list object, for the same aliasing reason Phase 2 §4.4 gives for the CLIP ref. Use `list(src)` at both sites.
- `upscale_method` differs by direction on purpose: **`"lanczos"` going up** (sharpest of the available kernels for enlargement), **`"area"` coming down** (a proper box-average, which is the correct anti-aliased downsample; `lanczos` down introduces ringing on a freshly-sampled tile). Both are in `ImageScale`'s live option list `["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]`. `crop` is `"disabled"` on both — we have already done the cropping and a `"center"` crop here would silently discard the tile's edges.
- Everything from `+2` through `+11` is Phase 2's chain verbatim, with tile dimensions substituted for canvas dimensions. The diff to read is small and deliberate.
- **Return value changes:** `apply_detail_regions()` now returns the last region's **`ImageCompositeMasked`** id (`+13`), not a `VAEDecode` id. Verified safe: `agent/image.py` calls it without binding the result, and no other caller exists. Document the change in the docstring anyway.

### 4.6 Hazards to add to the module docstring (greppable, in the style of the existing ones)

- **`RESIZE-SOURCE HAZARD`** — `ImageCompositeMasked.resize_source` must be `False`. `True` interpolates the source to the *destination's* (full-canvas) size and pastes the tile over the entire frame (§4.4).
- **`FEATHER-SCALE HAZARD`** — `DetailRegionSpec.feather` is in **canvas** pixels and must be scaled by the per-axis tile scale before reaching `FeatherMask`, which operates in **tile** pixels. Passing it through unscaled silently narrows every feather by the upscale factor (§4.3).
- **`CROP-BOUNDS HAZARD`** — ComfyUI's `ImageCrop` does not validate; it slices `image[:, y:y+h, x:x+w, :]` after only clamping `x`/`y` to the image bounds. A crop rect running off the canvas yields a **silently smaller tile** than `crop_w × crop_h`, which then mismatches the mask and the composite coordinates with no error message. `_region_crop_geometry()`'s clamps are the only thing preventing this; they are not decoration.
- **`AXIS-SCALE HAZARD`** — the tile's x and y scales differ after snapping to 16 and must be computed and applied independently (§4.3).
- Retain **`FEATHER-ORDER HAZARD`** and **`INPAINT-ENCODE HAZARD`** from Phase 2 verbatim. Both still apply; both are still the most likely silent regressions.

Also update the `250-299` block to `250-349` with the new per-region table, and record §3.3's revisit trigger for the community node pack.

---

## 5. `DetailRegionSpec` — two new fields, `agent/models.py`

The existing fields (`text`, `bbox`, `denoise`, `feather`, `grow_mask_by`, `cfg`, `steps`) all keep their exact current meanings and validators. Two fields are added, following the existing `Field(...)` + docstring-attribute conventions:

```python
    crop_padding: float = Field(default=0.25, ge=0.0, le=2.0)
    target_size: int = Field(default=1024, ge=256, le=2048)
```

**`crop_padding`** — the context ring around the grown rectangle, as a fraction of the grown rectangle's **own** width and height, per side. `0.25` means a rect 220px wide is cropped 55px wider on each side. Clamped to the canvas. It exists because a sampler given zero context has nothing to match skin tone, lighting direction, or grain against, and produces a visible patch (Phase 2 §10's "region prompt fights the global composition" risk). `0.0` is legal and means "crop exactly the grown rect" — useful for isolating whether context is helping. The upper bound of `2.0` is a fat-finger guard: at `2.0` the crop is 5× the region in each dimension, which for most regions clamps to the whole canvas and returns the behavior to something close to Phase 2.

  Reference point: the community pack's equivalent (`context_from_mask_extend_factor`) defaults to `1.2`, i.e. 10% per side of the mask's extent. `0.25` is deliberately more generous because our regions are large (a torso, not a blemish) and because §4.2 makes a wider crop nearly free.

**`target_size`** — the **long edge** of the sampled tile, in pixels, before the multiple-of-16 snap. The actual scale is `clamp(target_size / max(crop_w, crop_h), 1.0, 4.0)` (§4.3), so this is a target, not a guarantee: a small region hits the 4× cap first, and a region larger than `target_size` is sampled at its native crop size rather than downscaled.

  Default `1024` matches `FaceDetailer`'s `max_size` on both templates — the tile size Level 2 has been sampling at successfully on this pod for the entire life of the project. `ge=256` rejects a tile smaller than the model can do anything useful with. `le=2048` is the VRAM guard: it bounds the largest tile a fat-fingered config can request, and at 5 regions that bound is the difference between a job and an OOM.

**No validator interaction between the new fields and the existing ones**, and no new `model_validator`. `_check_bbox_in_bounds` is untouched. Both new fields are independently range-checked by `Field`, and every combination of legal values produces legal geometry by construction (§4.3's clamps), which is exactly the property that keeps the model free of graph knowledge.

**Field-by-field defaults are backward compatible:** the 3-4 existing experiment job configs under `experiments/configs/` validate unchanged and simply acquire `crop_padding=0.25, target_size=1024`. Their *renders* change — that is the entire point of this document — but nothing fails to parse.

**Sidecar:** `model_dump(mode="json")` picks the new fields up automatically, so a post-change sidecar records the tile geometry inputs. No change needed in `agent/image.py`'s sidecar code. Old sidecars lacking the keys still round-trip through `model_validate()` because both fields have defaults.

---

## 6. What actually changes for the three observed failures

Stated separately and honestly. These are **two different problems needing two different fixes**, and conflating them is how a fix gets credited to the wrong change.

### 6.1 Failure (1), incomplete clothing removal — expected to be fixed, or to become diagnosable

A 220×330 torso region with `crop_padding=0.25` crops to ~330×495, which at `target_size=1024` scales by `min(1024/495, 4.0) = 2.07×` to a 688×1024 tile — roughly **10× the tokens** covering the same garment. If §2.2's diagnosis is right, `denoise=0.85` should now fully replace the garment.

If it still does not, the diagnosis is no longer "not enough resolution", it is Phase 2 §10's last open question: **the model prior, not the mask, is the obstacle** — and the next lever is a content LoRA or an inpaint-specialized checkpoint, which is a different spec. Crop-and-stitch is what makes that conclusion trustworthy; today it cannot be reached because resolution is a live confound.

### 6.2 Failure (2), the strap fringe — expected to improve, with one residual cause that this does not fix

Two contributing causes, only one of which is resolution:

- **Resolution** (§2.2). Addressed. And the counter-intuitive "widening made it worse" behavior inverts (§4.2), so widening becomes a usable lever instead of a trap.
- **Edge placement.** A strap whose edge sits *inside* the mask boundary means the sampler sees a truncated strap as frozen context on one side and must decide what to do with it. More resolution lets it resolve that boundary coherently — which may mean *reconstructing the strap cleanly* rather than removing it. If the fringe becomes a crisp strap instead of a tassel, the mechanism is working and the **box** is wrong: it must either fully contain the strap or fully exclude it. That is a `bbox`/`grow_mask_by` adjustment by the operator, and §4.2 now makes containing it the cheap option.

Do not claim failure (2) as fixed without looking at *which* of those two outcomes the render produces.

### 6.3 Failure (3), the hip region producing zero change — NOT addressed here, and deliberately so

Crop-and-stitch does nothing for a mask that does not cover the garment (§2.4). A pelvis-anchored rectangle at Phase 3's `down_extend=0.40` covers a fraction of a loosely-draping skirt; upscaling the tile changes nothing about which pixels are masked.

The fix is the **`derive_hip_region()` garment mode** already identified in Phase 3: wider defaults (larger `down_extend`, non-zero horizontal expansion rather than inset) for the "remove a draping garment" case, distinct from the "resample the pelvis" case. That belongs in a Phase 3 amendment, with its own argued defaults and its own tests against `tests/test_pose_regions.py`'s hand-written joint dicts. **It is explicitly out of scope here.**

Two reasons to keep them separate rather than bundling:

1. **Attribution.** Ship both at once and a good render tells you nothing about which change earned it — and a bad one tells you nothing about which to revert.
2. **The blocking risk is different.** Garment mode reopens Phase 3 §5.8's honest limitation: a wider box is a box closer to a raised limb, and MediaPipe is least accurate exactly there. That needs the arm-overlap advisory and a human-review loop, which is a different conversation from node injection.

**Sequencing:** land crop-and-stitch first, re-run the torso case, and only then take on garment mode — with the torso case as a known-good control.

---

## 7. Test strategy

Follows the established repo pattern exactly: pure graph-mutation and pure-arithmetic tests, no GPU, no pod, no image content assertions. Real-render verification is backend-dev's live-pod work (§8), not pytest's.

### 7.1 `tests/test_models.py`

- Defaults: `crop_padding == 0.25`, `target_size == 1024` on a spec built with only the required fields. (A tripwire, honestly labelled as one — these defaults are §5's argued operating point.)
- Range rejection: `crop_padding=-0.1`, `crop_padding=2.1`, `target_size=255`, `target_size=2049` → `ValidationError` each.
- Accepted boundaries: `crop_padding=0.0`, `crop_padding=2.0`, `target_size=256`, `target_size=2048`.
- Round-trip: `DetailRegionSpec.model_validate(spec.model_dump(mode="json"))` equals the original with both new fields set to non-defaults — the sidecar contract.
- **Backward compatibility:** `model_validate()` on a dict with only Phase 2's keys succeeds and yields the new defaults. This is what proves the existing `experiments/configs/*.json` still load.
- Every existing `DetailRegionSpec` test must still pass **unmodified**. If one needs editing, a contract was broken that this document did not intend to break.

### 7.2 `tests/test_workflow_graph.py`

**Geometry** — against `_region_crop_geometry()` directly, no graph. This is where the risk lives and should be the bulk of the new tests.

- Known case, hand-computed: grown rect `(100, 200, 220, 330)` on a 768×1152 canvas, `crop_padding=0.25`, `target_size=1024`, `feather=32`. Assert every one of the 12 returned integers against values worked out by hand in the test's own comment. One fully-worked case is worth five approximate ones.
- **Clamping at the canvas edge:** a grown rect flush against `x=0` and against `y+h=height`. Assert `crop_x >= 0`, `crop_x + crop_w <= width`, `crop_y + crop_h <= height` — the `CROP-BOUNDS HAZARD` guard, and the highest-value assertion in the file because its failure mode is silent.
- **Mask-in-tile containment, as an invariant over many inputs:** for a spread of rects and paddings, always `0 <= mask_x`, `mask_x + mask_w <= tile_w`, same for y. Table-driven.
- **Per-axis scale:** a crop whose two axes snap differently (pick dimensions where `sw/cw != sh/ch`) and assert `mask_x`/`mask_y` use their own axis's scale. Docstring cites the `AXIS-SCALE HAZARD`. A shared-scale implementation must fail this test.
- **Never downscales:** a whole-canvas region (`bbox=(0,0,1,1)`) yields `tile_w >= crop_w` and `tile_h >= crop_h`, and `scale == 1.0` in effect. This pins §4.3's strict-improvement guarantee.
- **Upscale cap:** a tiny region (e.g. 20×20 grown) yields a tile no larger than `4 × crop`, snapped. Docstring cites `MAX_REGION_UPSCALE`.
- **Multiple-of-16:** `tile_w % 16 == 0` and `tile_h % 16 == 0` across the whole table.
- **Feather scaling and clamping:** `feather=32` with a ~2× scale yields `feather_x ≈ 64`; and a mask rect narrower than `2 × feather` yields a clamped `feather_x <= (mask_w - 1) // 2`, never an inverted or negative ramp.
- **`crop_padding=0.0`** yields `crop rect == grown rect` exactly.
- `_region_rect()`'s existing tests are untouched and must all still pass — that function does not change.

**Wiring** (rewrite of Phase 2's node-table tests against §4.5's table):

- `regions=()` → workflow equals a pre-call deepcopy, returns `None`, no key in `250-349` exists. **Unchanged behavior, unchanged test.**
- `N == 1` → nodes `250-263` exist with exactly the class types and inputs of §4.5; `264-269` do **not** exist; `250.inputs.image == ["44", 0]`; `263.inputs.destination == ["44", 0]`; `9.inputs.images == ["263", 0]`; return value `"263"`.
- **The two `SRC` references are equal in value but not the same list object** (`250.inputs.image is not 263.inputs.destination`). The aliasing guard, mirroring Phase 2's CLIP-ref test.
- `N == 2` → `250-263` and `270-283` exist; `270.inputs.image == ["263", 0]` and `283.inputs.destination == ["263", 0]` (region 1 crops *and* pastes into region 0's composited output); `9.inputs.images == ["283", 0]`.
- **`263.inputs.resize_source is False`**, its own test with a docstring citing §4.4. This is the one-boolean catastrophic failure.
- **`257.inputs.mask == ["255", 0]` and `263.inputs.mask == ["255", 0]`** — one mask chain, two consumers (§4.4).
- **Feather order preserved:** `254` is `FeatherMask` reading `["253", 0]`, `255` is `MaskComposite` with `source == ["254", 0]`. Docstring cites Phase 2 §2.4b. Carried forward, not deleted.
- **No `VAEEncodeForInpaint` anywhere in `250-349`.** Carried forward from Phase 2, docstring cites §2.3.
- **Scale directions:** `251.inputs.upscale_method == "lanczos"` with tile dims; `262.inputs.upscale_method == "area"` with crop dims; both `crop == "disabled"`.
- Guidance mapping (`259.guidance == region.cfg`, `260.cfg == 1.0`), seeds (`1001, 1002, 1003` for `seed=1000`), and verbatim passthrough of `text`/`denoise`/`steps` — all carried forward from Phase 2 at the new offsets.
- CLIP source resolution: the four Phase 2 tests (no LoRA → `["11", 0]`; one LoRA → `["100", 1]`; two LoRAs → `["101", 1]`; not aliased across regions) carried forward at offset `+8`.
- **FaceDetailer invariant:** `test_apply_detail_regions_does_not_touch_facedetailer` carried forward **verbatim in intent**, with the id range widened to `250-349`. Assert the whole `wf["43"]["inputs"]` and `wf["44"]["inputs"]` dicts against a pre-call deepcopy, and assert neither references any id in `250-349`. Do not weaken this test while touching the range.
- **`base_image` seam:** both Phase 3 ordering tests carried forward — `apply_base_image()` then `apply_detail_regions()` gives `250.inputs.image == ["220", 0]` **and** `263.inputs.destination == ["220", 0]`; the inverse order still reads `["44", 0]`. The second assertion is new and necessary: the composite's destination is a *second* place the base-image seam can be broken, and Phase 2 had only one.
- Errors, carried forward: 6 regions → `ValueError` before any mutation, and no `250-349` key injected; exactly 5 accepted (and the highest id injected is `343`); collision on a pre-existing `"270"`; missing `"6"`/`"9"`/`"10"`/`"30"`/`"40"` → `KeyError`; missing `"9"` with `regions=()` → no error; `width=0` → `ValueError`.

### 7.3 `tests/test_image.py`

- `detail_regions=()` → byte-identity against the no-feature baseline, and no `250-349` key. Unchanged in shape, widened in range.
- One region → submitted graph contains `250-263`; `9.inputs.images == ["263", 0]`; sidecar `detail_regions[0]` round-trips to an equal `DetailRegionSpec` **including the two new fields**.
- Canvas propagation: `spec.width=768, spec.height=1152` → the injected `ImageCrop`'s rect lies within those bounds, and `27.inputs.width == 768` after `patch_scalars`. Phase 2 §4.1's canvas-agreement contract, asserted at the only layer that can see both.
- 6 regions → `ValueError` and `client.submit` never awaited.
- FaceDetailer invariant re-asserted against the captured submitted graph.

### 7.4 Not tested, deliberately

- Image content: whether the garment is gone, whether the fringe is gone, whether the tile blends invisibly. Empirical and human-rated; §8 covers it.
- ComfyUI's `ImageCrop` / `ImageScale` / `composite()` semantics. Those are the vendor's. What is ours — and what §7.2 tests — is the geometry we hand them and the order we wire them in. The **one** vendor behavior this design leans on (`composite()` resizing the mask to the source, §4.4) is load-bearing enough that §9 item 3 makes it a live-render verification item rather than pretending a unit test can cover it.
- Anything requiring a live pod. Pods are ephemeral; a test that needs one fails on Mondays.

---

## 8. Migration and rollout

### 8.1 Replace `apply_detail_regions()` in place. No v2, no flag, no compatibility shim.

**Decision: same function name, same signature, same call sites, different internals and a widened node range.**

The argument, since "add it alongside and migrate" is the reflexive answer:

1. **Nothing has shipped a working result.** The mechanism this replaces has produced, across its entire life, zero renders anyone wanted to keep. There is nothing in production to protect.
2. **The blast radius is four files and three job configs.** Consumers: `agent/image.py` (one call, return value unused), `generate_from_json.py` (passes a list through), `witchcraft.py` (builds specs from a CLI flag), and `experiments/configs/{prompt_pose3_detail_region_test,prompt_staged_pass2,prompt_pose_derived_final}.json`. All three configs keep validating unchanged (§5). None of them names the mechanism.
3. **Two implementations would double the invariant surface.** The FaceDetailer non-rewire, the node-`6` CLIP resolution, the `base_image` ordering seam, and the node-`9` rewire would each need enforcing and testing in two places. Those are precisely the invariants that three prior specs each wrote a dedicated section to protect. Doubling them to preserve a mechanism that does not work is the trade backwards.
4. **Reversibility is `git revert`, which is the appropriate granularity here.** The change is one commit touching `agent/models.py`, `agent/workflow_graph.py`, and three test files. No persisted schema, no migration, no data at rest. Sidecars are additive and read by humans; an old sidecar still parses (§7.1).
5. **`DetailRegionSpec`'s field set is a superset of today's**, so the job-config surface is strictly additive. An operator's existing config file does not change.

What is explicitly **not** done, and why: no `use_crop_stitch: bool` field. A boolean that selects between two node-injection strategies means both code paths must be maintained, both tested, and the wrong one will be left on by a copied config. The thing a flag would buy — A/B comparison against the old mechanism — is better bought by rendering from the commit before the merge.

### 8.2 Order of operations

1. Merge with CI green — ruff, mypy, pytest — before any review agent is invoked (Iron Gate, zero exceptions).
2. **Confirm the node schemas against a live pod** (§9.1) *before* the first paid render, not after.
3. **Geometry smoke test at `denoise=1.0`** over a deliberately obvious rectangle (a quarter of the frame) with an unmistakable prompt, `crop_padding=0.25`. The changed area must land exactly where the bbox says. This separates *where the crop landed* from *how strong the effect is*, and it is the only cheap way to catch a transposed axis or an off-by-a-scale-factor. Do not skip to a real region.
4. **Stitch-seam check.** Same render at `feather=0` and `feather=48`. At `feather=0` a hard rectangular seam must be visible; at `48` it must not be. If the two are identical, either the `FEATHER-SCALE HAZARD` or the `FEATHER-ORDER HAZARD` has been hit — those are the two most likely silent implementation errors and they have no other symptom.
5. **The torso case**, at the same seed and `bbox` as the last Phase 2 failure render, `denoise=0.85`. This is the head-to-head that answers §6.1. Compare side by side with the Phase 2 output, not from memory.
6. **The strap case**, same seed, and classify the result per §6.2 — fringe gone, or fringe resolved into a clean strap. Record which.
7. **Only then** open the garment-mode conversation for the hip region (§6.3), with the torso case as a working control.

### 8.3 Observability

No metrics system exists in this repo and none should be added for this; it is a batch pipeline one operator runs by hand, and an alerting story for it would be theater. Per-render sidecar JSON remains the observable surface, and after this change it records `crop_padding` and `target_size` alongside everything else.

Three numbers are worth watching from the pod console:

- **Wall clock per region.** A region now samples a `tile_w × tile_h` tile instead of the full canvas. For a torso on a 768×1152 canvas that is ~688×1024 versus 768×1152 — comparable or slightly cheaper. **If per-region time goes up substantially, `target_size` or the upscale cap is producing a bigger tile than intended**; check the injected `ImageScale` dims in the sidecar's graph before suspecting anything else.
- **Peak VRAM.** The tile is bounded by `target_size ≤ 2048` snapped up, so the worst case is a ~2048×2048 sampler pass. That is the number to watch on the first `target_size=2048` experiment, and the reason the field has an upper bound at all.
- **Pass-2 wall clock in the staged flow** must stay a fraction of pass 1 (Phase 3 §9). Unchanged by this document, but the base-chain pruning property is easy to break accidentally and this is when someone would notice.

**Cost.** Unchanged in shape: each region is still one extra sampler pass, the 5-region cap is still the cost control, and the cap's *drift* justification is retired while its *billing* justification stands (§4.2).

---

## 9. Risks

- **Silent crop-bounds under-run (high impact, silent).** `ImageCrop` returns a smaller-than-requested tile when the rect runs off the canvas, and every downstream dimension then disagrees with no error. Mitigated by `_region_crop_geometry()`'s clamps, the `CROP-BOUNDS HAZARD` docstring block, and the §7.2 edge-clamp tests. **This is the most likely way this change ships broken.**
- **`resize_source=True` (catastrophic, loud-ish).** The tile is blown up to the full canvas and pasted over everything. One boolean. Mitigated by §4.4, its dedicated test, and rollout step 3 (it would be unmissable on the smoke render).
- **Feather passed through unscaled (medium impact, silent).** Every feather silently narrows by the upscale factor and seams reappear; reads as "crop-and-stitch has visible seams". Mitigated by the `FEATHER-SCALE HAZARD` block and rollout step 4.
- **Shared instead of per-axis scale (medium impact, subtle).** The mask lands up to 15 tile-pixels off on one axis — a small, consistent misregistration that reads as "the mask is slightly wrong" and will be misdiagnosed as a bbox problem. Mitigated by §7.2's per-axis test.
- **Upscale artifacts on small regions (medium impact, visible).** A 4× lanczos upscale of a 60px tattoo region is interpolation, not information; a low-denoise pass over it can bake in softness. `MAX_REGION_UPSCALE = 4.0` bounds it; if it bites, the lever is lowering `target_size` for that region, not raising the cap.
- **Tile aspect ratio far from the model's comfort zone.** A very tall thin region (e.g. 1:4) upscaled to a 1:4 tile is a shape Flux sees rarely and can render with distorted proportions. Mitigated in practice because `crop_padding` pulls every crop toward squarer, but worth knowing before blaming the mask. If it recurs, the fix is padding the crop toward a bounded aspect ratio — a `_region_crop_geometry()` change, additive, and out of scope until observed.
- **Node `30` (`ModelSamplingFlux`) still carries the template's stale `width`/`height` of 1024** — pre-existing, documented in Phase 2 §10, untouched here. Mildly *less* wrong now, since tiles cluster near 1024. Noted so a subtly-off tile is not mistaken for a crop-and-stitch regression.
- **The garment still does not disappear (medium impact, and the actual open question).** Nothing here guarantees §6.1 succeeds. If it fails *with* 10× the resolution, the conclusion is the model prior, and the next lever is a content LoRA or an inpaint checkpoint — a different spec. This document's success criterion is that the **mechanism** is correct and controllable, not that a particular render turns out.
- **Schema drift on `ImageCrop`.** Current ComfyUI master marks `ImageCrop` `is_deprecated=True` (display name "Crop Image (DEPRECATED)") in favor of `ImageCropV2`, which takes a single `BOUNDINGBOX` composite input instead of four ints. Deprecated core nodes stay registered and executable, and `ImageCrop`'s four-int surface is far better suited to API-format injection than a composite widget type, so `ImageCrop` is the correct choice today. **If a future pod's `/object_info` no longer lists `ImageCrop`, the migration is mechanical** — `ImageCropV2` with `{"crop_region": {"x": ..., "y": ..., "width": ..., "height": ...}}` — and the geometry helper does not change at all. Record this in the docstring so the failure is a five-minute fix rather than a re-derivation.

### 9.1 Live-schema verification — the one outstanding item before implementation

Every node class and input name in §4.5 was read from source, not guessed:

| Class | Source read | Inputs used |
|---|---|---|
| `ImageCrop` | ComfyUI `comfy_extras/nodes_images.py` (master, 2026-09-16) | `image: IMAGE, width: INT(min 1), height: INT(min 1), x: INT(min 0), y: INT(min 0)` |
| `ImageScale` | ComfyUI `nodes.py` | `image: IMAGE, upscale_method: COMBO[nearest-exact, bilinear, area, bicubic, lanczos], width: INT, height: INT, crop: COMBO[disabled, center]` |
| `ImageCompositeMasked` | ComfyUI `comfy_extras/nodes_mask.py` | `destination: IMAGE, source: IMAGE, x: INT(min 0), y: INT(min 0), resize_source: BOOLEAN, mask: MASK (optional)` |
| `SolidMask`, `FeatherMask`, `MaskComposite`, `VAEEncode`, `SetLatentNoiseMask`, `CLIPTextEncode`, `FluxGuidance`, `KSampler`, `VAEDecode` | Phase 2 §2.9, verified live on the pod 2026-09-16 | unchanged from Phase 2 |

**There is no live pod up at the time of writing, so the three new classes could not be confirmed against `/object_info`.** This is the same caveat Phase 1's spec carried for the ControlNet nodes, and it is resolved the same way: **backend-dev must `GET /object_info` for `ImageCrop`, `ImageScale`, and `ImageCompositeMasked` on the live pod and confirm the exact input names, types, and bounds before implementing §4.5's table.** If any differs from the table above, stop and amend this document rather than adapting in code — a table in a spec that disagrees with the graph it describes is worse than no table.

All three are ComfyUI **core**. **This change adds zero custom-node dependencies** (§3.2), preserving the Phase 2 property that Level 3 survives a bare ComfyUI install.

---

## 10. Success criteria

1. CI green: ruff, mypy, pytest.
2. `detail_regions=()` is proven byte-identical by test, at the graph level and at the `generate()` level, with the range widened to `250-349`.
3. Every Phase 2 and Phase 3 invariant test still passes, unmodified in intent: the FaceDetailer non-rewire, the node-`6` CLIP resolution (all four cases), the feather-before-composite order, the "no `VAEEncodeForInpaint`" assertion, and both `base_image` ordering tests — the last now asserting **both** the crop's `image` and the composite's `destination`.
4. `_region_crop_geometry()` is a pure function whose entire contract is covered by tests that need no graph, no pod, and no image — the same standard `_region_rect()` already meets.
5. Rollout steps 3 and 4 pass by eye: the crop lands where the bbox says, and `feather` demonstrably changes the seam.
6. The torso case (§6.1) renders and is compared side by side against the Phase 2 output at the same seed, and the outcome — fixed, or "resolution was not the obstacle" — is written down.
7. The hip/skirt case (§6.3) is **still open**, explicitly, and has not been silently folded into this change.

Whether the garment actually disappears is **not** a success criterion for this document (§9). It is the next experiment, and this change is what makes that experiment's result interpretable.
