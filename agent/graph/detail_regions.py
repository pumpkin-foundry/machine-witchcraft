"""Detail-region crop-and-stitch refinement for ComfyUI Flux graphs (legacy band 250-349)."""

from collections.abc import Sequence
from math import ceil, floor
from typing import Any, NamedTuple

from agent.graph.core import _TILE_MULTIPLE, _patch, _require_node, _snap_up, reserve
from agent.models import DetailRegionSpec

MAX_DETAIL_REGIONS = 5

# Beyond roughly 4x the sampled tile is interpolation rather than
# information -- the sampler starts hallucinating detail out of a blurry
# upscale. 4.0 matches Level 2 (FaceDetailer)'s own effective ratio: a
# typical 128-200px detected face dilated and resampled to guide_size=512
# lands at ~2.5-4x. Deliberately a module constant, not a DetailRegionSpec
# field (spec section 4.3).
MAX_REGION_UPSCALE = 4.0


def _region_rect(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    grow_mask_by: int,
) -> tuple[int, int, int, int]:
    """Convert a normalized bbox + grow_mask_by into a clamped pixel rect.

    Pure integer arithmetic -- no ComfyUI GrowMask node is used (see the
    module docstring's 250-299 design notes and spec section 2.4a).
    ``grow_mask_by`` inflates the rectangle by the same amount on each of
    the four sides, clamped to the canvas.

    ``floor`` on the start edge and ``ceil`` on the end edge are used
    deliberately instead of ``round()`` (which is banker's-rounding and
    would make the rect's size depend on rounding parity). This guarantees
    the pixel rectangle always covers at least the exact-arithmetic
    rectangle implied by the normalized bbox -- it may be up to 1px larger
    per edge due to floating-point representation, never smaller.

    Args:
        bbox: ``(x, y, w, h)`` as fractions of the canvas, origin top-left.
        width: Canvas width in pixels.
        height: Canvas height in pixels.
        grow_mask_by: Pixels to inflate the rect by on each side before
            clamping.

    Returns:
        ``(x0, y0, rw, rh)`` -- the clamped pixel rect's top-left corner
        and its width/height. Guaranteed ``1 <= rw <= width``,
        ``1 <= rh <= height``, ``x0 >= 0``, ``y0 >= 0``.
    """
    bx, by, bw, bh = bbox
    g = grow_mask_by

    x0 = floor(bx * width) - g
    y0 = floor(by * height) - g
    x1 = ceil((bx + bw) * width) + g
    y1 = ceil((by + bh) * height) + g

    x0 = max(0, min(x0, width - 1))
    y0 = max(0, min(y0, height - 1))
    x1 = max(x0 + 1, min(x1, width))
    y1 = max(y0 + 1, min(y1, height))

    return x0, y0, x1 - x0, y1 - y0


class _RegionCrop(NamedTuple):
    """Tile geometry for one crop-and-stitch detail region.

    All fields are ``int``. Returned by ``_region_crop_geometry()`` -- see
    that function's docstring for the arithmetic and
    docs/superpowers/specs/2026-09-16-flux-crop-stitch-refinement.md
    section 4.3 for the full worked derivation.

    Attributes:
        crop_x, crop_y, crop_w, crop_h: The ``ImageCrop`` rect, in CANVAS
            coordinates -- the grown rect plus a context padding ring,
            clamped to the canvas.
        tile_w, tile_h: The sampled tile size -- the crop rect scaled up
            (never down) toward ``target_size``, snapped up to a multiple
            of 16, capped at ``MAX_REGION_UPSCALE`` times the crop.
        mask_x, mask_y, mask_w, mask_h: The grown rect, expressed in TILE
            coordinates (i.e. where the un-padded region lands inside the
            upscaled tile).
        feather_x, feather_y: The feather ramp width, in TILE pixels, per
            axis -- ``DetailRegionSpec.feather`` (canvas pixels) scaled by
            each axis's own tile scale and clamped so an opaque core
            always survives.
    """

    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    tile_w: int
    tile_h: int
    mask_x: int
    mask_y: int
    mask_w: int
    mask_h: int
    feather_x: int
    feather_y: int


def _region_crop_geometry(
    rect: tuple[int, int, int, int],
    width: int,
    height: int,
    crop_padding: float,
    target_size: int,
    feather: int,
) -> _RegionCrop:
    """Compute crop-and-stitch tile geometry for one detail region.

    Pure integer arithmetic -- no graph, directly unit-testable, following
    ``_region_rect()``'s style exactly. See
    docs/superpowers/specs/2026-09-16-flux-crop-stitch-refinement.md
    section 4.3 for the full worked derivation and the rationale behind
    each clamp; each clamp below closes one of that section's named
    hazards (CROP-BOUNDS, AXIS-SCALE, FEATHER-SCALE).

    Args:
        rect: ``(gx, gy, gw, gh)`` -- the grown rect from ``_region_rect()``,
            in canvas pixel coordinates.
        width: Canvas width in pixels.
        height: Canvas height in pixels.
        crop_padding: Context ring around the grown rect, as a fraction of
            the grown rect's OWN width/height, per side.
        target_size: Target long edge of the sampled tile, in pixels,
            before the multiple-of-16 snap.
        feather: Feather ramp width, in CANVAS pixels (the meaning
            ``DetailRegionSpec.feather`` already has) -- scaled into tile
            pixels here.

    Returns:
        A ``_RegionCrop`` with all twelve geometry fields, guaranteeing
        ``1 <= mask_w <= tile_w``, ``1 <= mask_h <= tile_h``,
        ``mask_x, mask_y >= 0``, ``crop_x + crop_w <= width``,
        ``crop_y + crop_h <= height``, and ``tile_w, tile_h`` are
        non-negative multiples of 16 no smaller than ``crop_w``/``crop_h``
        respectively (scale is clamped to ``>= 1.0``).
    """
    gx, gy, gw, gh = rect

    # 1. Crop rect: a context ring, per-axis, sized from the grown rect's
    # OWN dimensions -- NOT a fixed pixel margin.
    pad_x = floor(crop_padding * gw)
    pad_y = floor(crop_padding * gh)
    cx = max(0, gx - pad_x)
    cy = max(0, gy - pad_y)
    cx1 = min(width, gx + gw + pad_x)
    cy1 = min(height, gy + gh + pad_y)
    cw = cx1 - cx  # >= gw >= 1, by construction (CROP-BOUNDS HAZARD guard)
    ch = cy1 - cy

    # 2. Tile size: scale the crop up toward target_size, clamped to
    # [1.0, MAX_REGION_UPSCALE] -- never downscales, never exceeds the cap.
    scale = target_size / max(cw, ch)
    scale = min(max(scale, 1.0), MAX_REGION_UPSCALE)
    sw = _snap_up(round(cw * scale), _TILE_MULTIPLE)
    sh = _snap_up(round(ch * scale), _TILE_MULTIPLE)

    # 3. Mask rect in TILE space -- SEPARATE per-axis scales (AXIS-SCALE
    # HAZARD), because snapping to 16 perturbs the two axes independently.
    fx_scale = sw / cw
    fy_scale = sh / ch
    mx = round((gx - cx) * fx_scale)
    my = round((gy - cy) * fy_scale)
    mw = max(1, round(gw * fx_scale))
    mh = max(1, round(gh * fy_scale))
    mx = max(0, min(mx, sw - 1))
    mw = max(1, min(mw, sw - mx))
    my = max(0, min(my, sh - 1))
    mh = max(1, min(mh, sh - my))

    # 4. Feather in TILE pixels (FEATHER-SCALE HAZARD) -- scaled per-axis,
    # clamped so an opaque core always survives at the mask rect's center.
    feather_x = min(round(feather * fx_scale), max(0, (mw - 1) // 2))
    feather_y = min(round(feather * fy_scale), max(0, (mh - 1) // 2))

    return _RegionCrop(
        crop_x=cx,
        crop_y=cy,
        crop_w=cw,
        crop_h=ch,
        tile_w=sw,
        tile_h=sh,
        mask_x=mx,
        mask_y=my,
        mask_w=mw,
        mask_h=mh,
        feather_x=feather_x,
        feather_y=feather_y,
    )


def apply_detail_regions(
    wf: dict[str, Any],
    regions: Sequence[DetailRegionSpec],
    *,
    width: int,
    height: int,
    seed: int,
) -> str | None:
    """Chain crop-and-stitch detail-region inpaint passes.

    Pure graph mutation, no I/O, no ComfyUI client -- mirrors apply_loras()
    and apply_controlnet(). Node ids live in the 250-349 range (see module
    docstring for the full 15-node-per-region table and the RESIZE-SOURCE /
    FEATHER-SCALE / CROP-BOUNDS / AXIS-SCALE / FEATHER-ORDER /
    NOISE-MASK/COMPOSITE-MASK DECOUPLING / INPAINT-ENCODE hazards).

    This supersedes Phase 2's pixel-space in-latent chain internals in
    place -- same name, same signature, same call sites, per
    docs/superpowers/specs/2026-09-16-flux-crop-stitch-refinement.md
    section 8.1. Each region now crops a padded rectangle out of its pixel
    source, upscales it to a sampled tile, runs the sampler on ONLY that
    tile, downscales the result back to the crop's native size, and pastes
    it back -- the same crop -> upscale -> sample -> paste pattern Level 2
    (FaceDetailer, nodes 43/44) already uses successfully in this repo.

    ORDERING CONTRACT (must be honored by callers):
      - Must be called AFTER apply_loras(). This function resolves the
        region CLIP source by reading node "6"'s ``clip`` input, which
        apply_loras() rewires when a LoRA stack is present. Calling this
        first silently encodes region prompts with the base CLIP.
      - ``width``/``height`` must be the dimensions of the image that will
        actually flow into node "9"'s ``images`` input. In a normal
        (non-staged) job that is patch_scalars()'s node "27" values, i.e.
        spec.width/spec.height. STAGED-CANVAS HAZARD: in the staged flow
        (base_image set, see the "220-229" module-docstring block) that is
        NOT spec.width/spec.height -- it is the uploaded base image's own
        pixel size, since apply_base_image() prunes the base chain that
        would otherwise honor spec.width/spec.height. A mismatch produces a
        crop/mask geometry computed against the wrong canvas size, silently
        (see docs/superpowers/specs/2026-09-16-clothing-segmentation-
        regions.md section 18 for the confirmed real-world failure this
        caused).
      - Relative order versus apply_controlnet() is not load-bearing -- the
        two touch disjoint node ranges and disjoint edges.

    ARCHITECTURAL INVARIANT (spec section 5, extending Phase 1 section 5):
    nodes "43"/"44" (FaceDetailer, face and hand) are NOT rewired here and
    this phase's per-region conditioning must never reach them. A region
    prompt like "bare skin, no clothing" describes a torso rectangle; fed
    to FaceDetailer as its positive conditioning it would resample a
    cropped 512px face tile toward that description, a distinctly
    horrible failure. FaceDetailer keeps reading the global ["26", 0]
    conditioning. This is enforced by
    test_apply_detail_regions_does_not_touch_facedetailer in
    tests/test_workflow_graph.py -- do not remove that test.

    Regions chain in PIXEL space: region k > 0 reads region (k-1)'s
    ImageCompositeMasked output (the full-canvas pasted-back result), so
    each region is a full crop -> upscale -> sample -> paste pass. Region
    0's pixel source is whatever node "9" (SaveImage)'s current ``images``
    input points at, captured BEFORE any injection -- on both current
    templates this resolves to ["44", 0] (the hand detailer's output), but
    this function does not hardcode that, so a template without a
    detailer chain works without a special case. After the loop, node "9"
    is rewired to the last region's ImageCompositeMasked output.

    Args:
        wf: The workflow graph dict to mutate in place.
        regions: Ordered sequence of detail regions to chain, in pixel-
            space application order (later regions see earlier regions'
            output; overlapping regions are allowed and the later region
            wins in the intersection -- this is a documented property, not
            a bug). An empty sequence returns immediately and mutates
            nothing -- not even a read of node "9" is required in that
            case.
        width: Canvas width in pixels. Must match spec.width.
        height: Canvas height in pixels. Must match spec.height.
        seed: The job's base seed. Region k's KSampler seed is
            ``(seed + 1 + k) % 2**64`` -- deterministic, distinct from the
            base seed, and within KSampler's live range.

    Returns:
        The node id of the last region's ImageCompositeMasked node, or
        None when ``regions`` is empty. (Changed from Phase 2, which
        returned a VAEDecode id -- safe because agent/image.py calls this
        without binding the result and no other caller exists.)

    Raises:
        ValueError: If ``len(regions) > MAX_DETAIL_REGIONS`` (checked
            first, before any mutation -- each region is a full extra
            sampler pass and an unbounded count turns a job-JSON typo into
            an hour-long pod bill); if a node id this function needs to
            inject already exists in ``wf`` (via reserve()); or if
            ``width < 1`` or ``height < 1``.
        KeyError: If template-owned prerequisite nodes "6", "9", "10",
            "30", or "40" are missing from ``wf``. Node "44" is not
            required by id -- it is reached indirectly through node "9".
    """
    if len(regions) > MAX_DETAIL_REGIONS:
        raise ValueError(
            f"apply_detail_regions() received {len(regions)} regions, exceeding the "
            f"cap of {MAX_DETAIL_REGIONS} -- each region is a full extra sampler pass, "
            "so an unbounded count turns a job-JSON typo into an hour-long pod bill"
        )
    if width < 1 or height < 1:
        raise ValueError(
            f"apply_detail_regions() requires width >= 1 and height >= 1, got "
            f"width={width}, height={height}"
        )

    if not regions:
        return None

    _require_node(wf, "6")
    _require_node(wf, "9")
    _require_node(wf, "10")
    _require_node(wf, "30")
    _require_node(wf, "40")

    # Region CLIP source resolution: read it from node "6", the main
    # positive encoder, which apply_loras() already rewires to
    # [last_lora_node_id, 1] when a stack is present (or leaves at the
    # template's ["11", 0] otherwise). This makes "region text encoders
    # always use the same CLIP source as the main positive prompt" a
    # self-maintaining contract with exactly one place that decides what
    # CLIP means. Copied (not aliased) so a later in-place mutation of one
    # region's clip ref can't silently rewire all of them.
    clip_ref = list(wf["6"]["inputs"]["clip"])

    src: list[Any] = list(wf["9"]["inputs"]["images"])
    last_composite_id = ""
    for k, region in enumerate(regions):
        base = 250 + 20 * k

        node_ids = [str(base + offset) for offset in range(15)]
        grown_rect = _region_rect(region.bbox, width, height, region.grow_mask_by)
        crop = _region_crop_geometry(
            grown_rect, width, height, region.crop_padding, region.target_size, region.feather
        )

        node_defs = [
            {
                "image": list(src),
                "width": crop.crop_w,
                "height": crop.crop_h,
                "x": crop.crop_x,
                "y": crop.crop_y,
            },  # +0 ImageCrop -- independent SRC copy #1 (what gets cropped)
            {
                "image": [node_ids[0], 0],
                "upscale_method": "lanczos",
                "width": crop.tile_w,
                "height": crop.tile_h,
                "crop": "disabled",
            },  # +1 ImageScale up -- lanczos is sharpest for enlargement
            {
                "value": 0.0,
                "width": crop.tile_w,
                "height": crop.tile_h,
            },  # +2 SolidMask (dest, tile-sized)
            {
                "value": 1.0,
                "width": crop.mask_w,
                "height": crop.mask_h,
            },  # +3 SolidMask (source, mask-rect-sized)
            {
                "mask": [node_ids[3], 0],
                "left": crop.feather_x,
                "top": crop.feather_y,
                "right": crop.feather_x,
                "bottom": crop.feather_y,
            },  # +4 FeatherMask -- feathers the mask-rect-sized mask, BEFORE compositing
            {
                "destination": [node_ids[2], 0],
                "source": [node_ids[4], 0],
                "x": crop.mask_x,
                "y": crop.mask_y,
                "operation": "add",
            },  # +5 MaskComposite -- FEATHERED tile mask, used ONLY at +13
            {
                "pixels": [node_ids[1], 0],
                "vae": ["10", 0],
            },  # +6 VAEEncode (plain -- not VAEEncodeForInpaint)
            {"samples": [node_ids[6], 0], "mask": [node_ids[14], 0]},  # +7 SetLatentNoiseMask
            {"text": region.text, "clip": list(clip_ref)},  # +8 CLIPTextEncode
            {"conditioning": [node_ids[8], 0], "guidance": region.cfg},  # +9 FluxGuidance
            {
                "model": ["30", 0],
                "seed": (seed + 1 + k) % 2**64,
                "steps": region.steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": [node_ids[9], 0],
                "negative": ["40", 0],
                "latent_image": [node_ids[7], 0],
                "denoise": region.denoise,
            },  # +10 KSampler
            {"samples": [node_ids[10], 0], "vae": ["10", 0]},  # +11 VAEDecode
            {
                "image": [node_ids[11], 0],
                "upscale_method": "area",
                "width": crop.crop_w,
                "height": crop.crop_h,
                "crop": "disabled",
            },  # +12 ImageScale down -- area is a proper anti-aliased downsample
            {
                "destination": list(src),
                "source": [node_ids[12], 0],
                "x": crop.crop_x,
                "y": crop.crop_y,
                "resize_source": False,
                "mask": [node_ids[5], 0],
            },  # +13 ImageCompositeMasked -- independent SRC copy #2 (what gets pasted into).
            # resize_source MUST be False (RESIZE-SOURCE HAZARD): True would
            # interpolate this tile up to the full-canvas destination size
            # and paste it over the entire frame. Mask stays the FEATHERED
            # +5 mask -- unchanged by the noise-mask/composite-mask
            # decoupling fix.
            {
                "destination": [node_ids[2], 0],
                "source": [node_ids[3], 0],
                "x": crop.mask_x,
                "y": crop.mask_y,
                "operation": "add",
            },  # +14 MaskComposite -- HARD (unfeathered) tile mask, fed
            # directly from +2/+3 (no +4 FeatherMask). Used ONLY as +7's
            # noise mask -- see NOISE-MASK/COMPOSITE-MASK DECOUPLING HAZARD
            # in the module docstring.
        ]
        class_types = [
            "ImageCrop",
            "ImageScale",
            "SolidMask",
            "SolidMask",
            "FeatherMask",
            "MaskComposite",
            "VAEEncode",
            "SetLatentNoiseMask",
            "CLIPTextEncode",
            "FluxGuidance",
            "KSampler",
            "VAEDecode",
            "ImageScale",
            "ImageCompositeMasked",
            "MaskComposite",
        ]
        for node_id, inputs, class_type in zip(node_ids, node_defs, class_types, strict=True):
            reserve(wf, node_id)
            wf[node_id] = {"inputs": inputs, "class_type": class_type}

        last_composite_id = node_ids[13]
        src = [last_composite_id, 0]

    _patch(wf, "9", "images", src)

    return last_composite_id
