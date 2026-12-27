"""Masked skin high-frequency texture metric (Inc 4, spec 5.3, HF-01..HF-18).

Computes 4-neighbor discrete Laplacian variance on luma strictly inside an
eroded skin mask, with area downscaling to 768 short edge, flat-region grain
control, lossy-format detection, and debug-mask overlay output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from agent.qa.models import MetricResult, MetricThresholdConfig, MetricVerdict, WardrobeMode

LOSSY_FORMATS: frozenset[str] = frozenset({"JPEG", "JPG", "WEBP"})
SKIN_MASK_CLASSES: frozenset[str] = frozenset({"torso", "arms", "legs"})


def to_luma(image: NDArray[np.floating[Any]] | NDArray[np.uint8]) -> NDArray[np.float64]:
    """Convert RGB uint8/float or 2D array to float64 BT.601 luma."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    raise ValueError(f"unsupported image shape for luma conversion: {arr.shape}")


def _erode_binary_mask(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    """Square morphological erosion of ``mask`` by ``radius`` pixels (pure numpy)."""
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    k = 2 * radius + 1
    if h < k or w < k:
        return np.zeros_like(mask, dtype=np.bool_)
    padded = np.pad(mask.astype(np.int64), radius, mode="constant", constant_values=0)
    # 2D integral image for O(H*W) exact square erosion regardless of radius.
    integ = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    integ = integ.cumsum(axis=0).cumsum(axis=1)
    window_sum = integ[k:, k:] - integ[:-k, k:] - integ[k:, :-k] + integ[:-k, :-k]
    return np.asarray(window_sum == (k * k), dtype=np.bool_)


def _local_std_7x7(luma: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute 7x7 local standard deviation of ``luma`` via integral images."""
    r = 3
    k = 7
    area = float(k * k)
    pad_x = np.pad(luma, r, mode="reflect")
    pad_x2 = pad_x * pad_x

    def _box_sum(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        integ = np.pad(arr, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
        integ = integ.cumsum(axis=0).cumsum(axis=1)
        return np.asarray(
            integ[k:, k:] - integ[:-k, k:] - integ[k:, :-k] + integ[:-k, :-k],
            dtype=np.float64,
        )

    mean = _box_sum(pad_x) / area
    mean_sq = _box_sum(pad_x2) / area
    var = np.maximum(0.0, mean_sq - mean * mean)
    return np.asarray(np.sqrt(var), dtype=np.float64)


def _downscale_area(
    luma: NDArray[np.float64],
    mask: NDArray[np.bool_],
    target_short_edge: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], float]:
    """Downscale luma (BOX/area) and mask (NEAREST) so short edge == target_short_edge."""
    h, w = luma.shape
    short_edge = min(h, w)
    if short_edge <= target_short_edge:
        return luma, mask, 1.0

    scale = target_short_edge / float(short_edge)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    luma_img = Image.fromarray(luma.astype(np.float32), mode="F")
    resized_luma = np.asarray(
        luma_img.resize((new_w, new_h), resample=Image.Resampling.BOX),
        dtype=np.float64,
    )
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized_mask = (
        np.asarray(
            mask_img.resize((new_w, new_h), resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        > 0
    )
    return resized_luma, resized_mask, scale


def _laplacian_4(luma: NDArray[np.float64]) -> NDArray[np.float64]:
    """4-neighbor discrete Laplacian ``4*c - u - d - l - r`` on interior pixels."""
    out = np.zeros_like(luma, dtype=np.float64)
    out[1:-1, 1:-1] = (
        4.0 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1] - luma[1:-1, :-2] - luma[1:-1, 2:]
    )
    return out


_TILE_PX = 64
_MIN_TILE_VALID_PX = 256


def _tile_grain_ratios(
    lap: NDArray[np.float64], local_std: NDArray[np.float64], valid: NDArray[np.bool_]
) -> list[float]:
    """Per-64px-tile grain ratio (lowest-decile-local-std Laplacian variance / tile variance).

    A whole-mask ratio hides grain confined to part of the mask (a half-grained mask averages to
    a pass); tiles expose it. Tiles with < 256 valid pixels are ignored.
    """
    h, w = valid.shape
    ratios: list[float] = []
    for y in range(0, h, _TILE_PX):
        for x in range(0, w, _TILE_PX):
            sel = valid[y : y + _TILE_PX, x : x + _TILE_PX]
            if int(sel.sum()) < _MIN_TILE_VALID_PX:
                continue
            lv = lap[y : y + _TILE_PX, x : x + _TILE_PX][sel]
            ls = local_std[y : y + _TILE_PX, x : x + _TILE_PX][sel]
            total = float(np.var(lv))
            if total <= 1e-9:
                ratios.append(0.0)
                continue
            flat = ls <= float(np.percentile(ls, 10))
            ratios.append(float(np.var(lv[flat])) / total if int(flat.sum()) >= 4 else 0.0)
    return ratios


def _lap_var(luma: NDArray[np.float64]) -> float:
    if min(luma.shape) < 8:
        return 0.0
    return float(np.var(_laplacian_4(luma)[2:-2, 2:-2]))


def _two_scale_ratio(luma: NDArray[np.float64]) -> float | None:
    """Laplacian variance at 1x over 2x (box) downsample. White pixel-scale noise gives ~4;
    natural/blurred texture is well below 1."""
    h, w = (luma.shape[0] // 2) * 2, (luma.shape[1] // 2) * 2
    if min(h, w) < 32:
        return None
    half = luma[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    v2 = _lap_var(half)
    return _lap_var(luma[:h, :w]) / v2 if v2 > 1e-9 else None


def _upscale_duplication(luma: NDArray[np.float64], region: NDArray[np.bool_]) -> float:
    """How strongly neighbouring pixel pairs alternate between 'identical' and 'different'.

    A nearest-neighbour 2x upscale makes pairs (2k, 2k+1) identical while pairs (2k+1, 2k+2)
    differ. Returns max over axes of larger/smaller mean |difference| (1.0 = no pattern).
    """
    best = 1.0
    for arr, reg in ((luma, region), (luma.T, region.T)):
        w = (arr.shape[1] - 2) // 2 * 2
        if w < 8:
            continue
        a, r = arr[:, : w + 2], reg[:, : w + 2]
        even = np.abs(a[:, 0:w:2] - a[:, 1:w:2])
        odd = np.abs(a[:, 1:w:2] - a[:, 2 : w + 2 : 2])
        ok = r[:, 0:w:2] & r[:, 1:w:2] & r[:, 2 : w + 2 : 2]
        if int(ok.sum()) < 64:
            continue
        de, do = float(even[ok].mean()), float(odd[ok].mean())
        lo, hi = min(de, do), max(de, do)
        if hi > 1e-6:
            best = max(best, hi / max(lo, 0.02 * hi))
    return best


def _jpeg_blockiness(luma: NDArray[np.float64], region: NDArray[np.bool_]) -> float:
    """Gradient energy on the 8x8 grid boundaries over the mean elsewhere (JPEG ~ >1.15).

    Measured on pixel data, so a JPEG re-saved as PNG is still caught.
    """
    best = 1.0
    for arr, reg in ((luma, region), (luma.T, region.T)):
        grad = np.abs(np.diff(arr, axis=1))  # grad[:, j] between columns j and j+1
        ok = reg[:, :-1] & reg[:, 1:]
        cols = np.arange(grad.shape[1]) % 8
        on, off = ok & (cols == 7), ok & (cols != 7)
        if int(on.sum()) < 64 or int(off.sum()) < 64:
            continue
        g_on, g_off = float(grad[on].mean()), float(grad[off].mean())
        if g_off > 1e-6:
            best = max(best, g_on / g_off)
    return best


def compute_skin_hf(
    image: NDArray[np.floating[Any]] | NDArray[np.uint8],
    skin_mask: NDArray[np.bool_],
    *,
    source_format: str,
    wardrobe_mode: WardrobeMode,
    config: MetricThresholdConfig,
    class_px_pre: dict[str, int] | None = None,
    class_px_post: dict[str, int] | None = None,
) -> MetricResult:
    """Compute masked skin HF texture metric per spec 5.3 (C9, HF-01..HF-18)."""
    lo = float(config.params.get("lo", 15.0))
    hi = float(config.params.get("hi", 180.0))
    grain_ratio_max = float(config.params.get("grain_ratio_max", 0.50))
    min_mask_area_ratio = float(config.params.get("min_mask_area_ratio", 0.02))
    canonical_short = int(config.params.get("canonical_short_edge", 768))

    luma_native = to_luma(image)
    mask_native = np.asarray(skin_mask, dtype=np.bool_)
    if luma_native.shape != mask_native.shape:
        raise ValueError(
            f"skin_mask shape {mask_native.shape} does not match image shape {luma_native.shape}"
        )

    native_h, native_w = luma_native.shape
    native_short_edge = min(native_h, native_w)
    fmt = source_format.upper()
    is_lossy = fmt in LOSSY_FORMATS
    blockiness = _jpeg_blockiness(luma_native, mask_native)
    blockiness_max = float(config.params.get("jpeg_blockiness_max", 1.15))
    blocky = blockiness > blockiness_max
    if blocky:
        is_lossy = True  # a JPEG saved as PNG is still lossy: exclude from calibration

    reasons: list[str] = []
    if is_lossy:
        reasons.append("lossy_source")
    if blocky and fmt not in LOSSY_FORMATS:
        reasons.append("jpeg_blockiness_detected")

    if native_short_edge > canonical_short:
        luma, mask, scale_factor = _downscale_area(luma_native, mask_native, canonical_short)
    else:
        luma, mask, scale_factor = luma_native, mask_native, 1.0
        if native_short_edge < canonical_short:
            reasons.append("below_canonical_resolution")

    work_h, work_w = luma.shape
    work_short = min(work_h, work_w)
    erosion_px = max(1, round(0.02 * work_short))
    eroded = _erode_binary_mask(mask, erosion_px)

    total_px = work_h * work_w
    raw_px = int(mask.sum())
    eroded_px = int(eroded.sum())
    eroded_ratio = eroded_px / float(total_px) if total_px > 0 else 0.0

    # Strict 3x3-inside-mask rule: erode by 1 more px so every 3x3 neighborhood stays inside eroded.
    valid_3x3 = _erode_binary_mask(eroded, 1)
    valid_3x3[0, :] = False
    valid_3x3[-1, :] = False
    valid_3x3[:, 0] = False
    valid_3x3[:, -1] = False
    valid_px = int(valid_3x3.sum())

    base_details: dict[str, Any] = {
        "source_format": fmt,
        "exclude_from_calibration": is_lossy,
        "native_short_edge": native_short_edge,
        "scale_factor": round(scale_factor, 6),
        "erosion_px": erosion_px,
        "skin_px_pre": raw_px,
        "skin_px_post": eroded_px,
        "skin_area_ratio_post": round(eroded_ratio, 6),
        "valid_3x3_px": valid_px,
        "class_px_pre": class_px_pre or {},
        "class_px_post": class_px_post or {},
    }

    if eroded_ratio < min_mask_area_ratio or valid_px < 16:
        if wardrobe_mode == "clothed":
            return MetricResult(
                name="skin_hf",
                verdict="skip",
                value=None,
                calibrated=config.calibrated,
                gating=config.gating,
                edges="inclusive",
                reasons=[*reasons, "insufficient_skin_area"],
                details=base_details,
            )
        return MetricResult(
            name="skin_hf",
            verdict="warn",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=[*reasons, "nude_but_no_skin_found"],
            details=base_details,
        )

    lap = _laplacian_4(luma)
    lap_vals = lap[valid_3x3]
    skin_hf_val = float(np.var(lap_vals))

    # Flat-region grain control (HF-03): lowest decile of 7x7 local luma std inside valid_3x3.
    local_std = _local_std_7x7(luma)[valid_3x3]
    decile_cut = float(np.percentile(local_std, 10))
    flat_sel = local_std <= decile_cut
    grain_hf_val = float(np.var(lap_vals[flat_sel])) if int(flat_sel.sum()) >= 4 else 0.0
    grain_ratio = grain_hf_val / skin_hf_val if skin_hf_val > 1e-9 else 0.0

    tile_ratios = _tile_grain_ratios(lap, _local_std_7x7(luma), valid_3x3)
    tile_p90 = float(np.percentile(tile_ratios, 90)) if tile_ratios else 0.0
    two_scale = _two_scale_ratio(luma)
    two_scale_max = float(config.params.get("two_scale_ratio_max", 3.0))
    upscale_dup = _upscale_duplication(luma_native, mask_native)

    if max(grain_ratio, tile_p90) > grain_ratio_max:
        reasons.append("grain_dominated")
    if two_scale is not None and two_scale >= two_scale_max:
        reasons.append("pixel_scale_noise")
    if upscale_dup >= float(config.params.get("upscale_dup_max", 3.0)):
        reasons.append("upscaled_source")

    in_band = lo <= skin_hf_val <= hi
    if not in_band:
        reasons.append("below_hf_band" if skin_hf_val < lo else "above_hf_band")

    verdict: MetricVerdict
    if not in_band:
        verdict = "fail" if (config.calibrated and config.gating and not is_lossy) else "warn"
    elif reasons:
        verdict = "warn"
    else:
        verdict = "pass"

    base_details.update(
        {
            "skin_hf_masked": round(skin_hf_val, 4),
            "grain_hf": round(grain_hf_val, 4),
            "grain_ratio": round(grain_ratio, 4),
            "tile_grain_p90": round(tile_p90, 4),
            "two_scale_ratio": round(two_scale, 4) if two_scale is not None else None,
            "upscale_duplication": round(upscale_dup, 4),
            "jpeg_blockiness": round(blockiness, 4),
            "band": [lo, hi],
        }
    )

    return MetricResult(
        name="skin_hf",
        verdict=verdict,
        value=round(skin_hf_val, 4),
        calibrated=config.calibrated,
        gating=config.gating,
        edges="inclusive",
        reasons=reasons,
        details=base_details,
    )


def write_debug_mask_overlay(
    image_path: Path,
    raw_mask: NDArray[np.bool_],
    eroded_mask: NDArray[np.bool_],
    out_path: Path,
) -> Path:
    """Save a visual overlay PNG showing raw skin mask (yellow) and eroded core (green)."""
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32)

    h, w, _ = rgb.shape
    raw_b = np.asarray(raw_mask, dtype=np.bool_)
    eroded_b = np.asarray(eroded_mask, dtype=np.bool_)
    if raw_b.shape != (h, w):
        raw_b = (
            np.asarray(
                Image.fromarray(raw_b.astype(np.uint8) * 255).resize(
                    (w, h), resample=Image.Resampling.NEAREST
                )
            )
            > 0
        )
    if eroded_b.shape != (h, w):
        eroded_b = (
            np.asarray(
                Image.fromarray(eroded_b.astype(np.uint8) * 255).resize(
                    (w, h), resample=Image.Resampling.NEAREST
                )
            )
            > 0
        )

    overlay = rgb.copy()
    rim = raw_b & ~eroded_b
    overlay[rim] = 0.55 * overlay[rim] + 0.45 * np.array([255.0, 220.0, 0.0], dtype=np.float32)
    overlay[eroded_b] = 0.65 * overlay[eroded_b] + 0.35 * np.array(
        [0.0, 220.0, 80.0], dtype=np.float32
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB").save(out_path)
    return out_path
