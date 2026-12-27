"""Clothing-leak metric for nude renders (Inc 4, spec 5.4, C10, LK-01..LK-12).

Garment classes for ``nude``: ``{top, dress, skirt, pants, scarf}``.
``belt`` is explicitly excluded and reported separately as ``belt_px`` (so a
pearl waist chain / moti kamarbandh is never a false leak, LK-03).
``jewelry`` is never a garment.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from agent.qa.models import MetricResult, MetricThresholdConfig, MetricVerdict, WardrobeMode

GARMENT_CLASS_NAMES: Final[frozenset[str]] = frozenset({"top", "dress", "skirt", "pants", "scarf"})
TORSO_CLASS_NAME: Final[str] = "torso"
BELT_CLASS_NAME: Final[str] = "belt"
DRESS_CLASS_NAME: Final[str] = "dress"
BODY_CLASS_NAMES: Final[frozenset[str]] = frozenset(
    {"face", "torso", "arms", "hands", "legs", "feet"}
)
NON_BODY_NAMES: Final[frozenset[str]] = frozenset({"background", "bg", "hair", "hat", "bag"})


def class_ids_for(
    id2label: Mapping[int, str],
    names: Iterable[str],
    *,
    strict: bool = True,
) -> set[int]:
    """Resolve semantic class names to integer ids via ``id2label`` (LK-10).

    When ``strict=True``, raises ``ValueError`` if any requested name is absent
    from ``id2label`` so vocabulary drift never silently returns 0.
    """
    lower_to_ids: dict[str, set[int]] = {}
    for cid, label in id2label.items():
        lower_to_ids.setdefault(label.strip().lower(), set()).add(int(cid))

    matched: set[int] = set()
    missing: list[str] = []
    for name in names:
        key = name.strip().lower()
        ids = lower_to_ids.get(key)
        if not ids:
            missing.append(name)
        else:
            matched.update(ids)
    if strict and missing:
        raise ValueError(
            f"unknown parser class name(s) {sorted(missing)!r} in id2label vocabulary "
            f"(available: {sorted(lower_to_ids.keys())})"
        )
    return matched


def evaluate_clothing_leak(
    label_map: NDArray[np.integer[Any]],
    id2label: Mapping[int, str],
    *,
    wardrobe_mode: WardrobeMode,
    config: MetricThresholdConfig,
) -> MetricResult:
    """Evaluate clothing leak on a semantic human-parser label map (spec 5.4)."""
    max_leak_ratio = float(config.params.get("max_leak_ratio", 0.05))
    drape_mismatch = float(config.params.get("drape_mismatch_threshold", 0.30))
    torso_absorbed_thr = float(config.params.get("torso_absorbed_ratio", 0.05))

    garment_ids = class_ids_for(id2label, GARMENT_CLASS_NAMES, strict=True)
    torso_ids = class_ids_for(id2label, (TORSO_CLASS_NAME,), strict=True)
    dress_ids = class_ids_for(id2label, (DRESS_CLASS_NAME,), strict=True)
    belt_ids = class_ids_for(id2label, (BELT_CLASS_NAME,), strict=False)
    non_body_ids = class_ids_for(id2label, NON_BODY_NAMES, strict=False)

    arr = np.asarray(label_map)
    torso_mask = np.isin(arr, list(torso_ids))
    garment_mask_full = np.isin(arr, list(garment_ids))
    dress_mask_full = np.isin(arr, list(dress_ids))
    belt_mask = np.isin(arr, list(belt_ids)) if belt_ids else np.zeros_like(torso_mask)
    body_mask = ~np.isin(arr, list(non_body_ids)) if non_body_ids else (arr > 0)

    torso_px = int(torso_mask.sum())
    garment_px_full = int(garment_mask_full.sum())
    dress_px_full = int(dress_mask_full.sum())
    belt_px = int(belt_mask.sum())
    body_px = int(body_mask.sum())
    drape_coverage = garment_px_full / float(body_px) if body_px > 0 else 0.0

    # LK-07 (fixed, H2-E): garments are counted over the WHOLE body extent, not just the torso
    # rows: a skirt, shorts or jeans sit BELOW the torso and must not pass. The window only
    # drops garment pixels above the highest body pixel (off the body). Belt and jewelry are
    # not garment classes, so a waist chain never counts.
    body_ids = class_ids_for(id2label, BODY_CLASS_NAMES, strict=False)
    body_part_mask = np.isin(arr, list(body_ids)) if body_ids else torso_mask
    if body_part_mask.any():
        top = int(np.where(body_part_mask.any(axis=1))[0][0])
        garment_px_window = int(garment_mask_full[top:, :].sum())
    else:
        garment_px_window = garment_px_full

    details: dict[str, Any] = {
        "wardrobe_mode": wardrobe_mode,
        "torso_px": torso_px,
        "garment_px_window": garment_px_window,
        "garment_px_full": garment_px_full,
        "dress_px_full": dress_px_full,
        "belt_px": belt_px,
        "body_px": body_px,
        "drape_coverage": round(drape_coverage, 6),
    }

    if wardrobe_mode in ("clothed", "nude_draped"):
        return MetricResult(
            name="clothing_leak",
            verdict="skip",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=[f"skipped_for_{wardrobe_mode}"],
            details=details,
        )

    # Under wardrobe_mode == "nude":
    denom = garment_px_window + torso_px
    if denom == 0:
        return MetricResult(
            name="clothing_leak",
            verdict="error",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=["no_torso"],
            details=details,
        )

    leak_ratio = garment_px_window / float(denom)
    reasons: list[str] = []

    # LK-08: torso absorbed into dress.
    torso_body_ratio = torso_px / float(body_px) if body_px > 0 else 0.0
    if torso_body_ratio < torso_absorbed_thr and dress_px_full > 0:
        reasons.append("torso_absorbed")

    # LK-06: draped saree accidentally labelled mode="nude".
    if drape_coverage > drape_mismatch:
        reasons.append("mode_mismatch_draped?")

    verdict: MetricVerdict
    if leak_ratio > max_leak_ratio:
        reasons.append("clothing_leak_detected")
        verdict = "fail" if (config.calibrated and config.gating) else "warn"
    elif reasons:
        verdict = "warn"
    else:
        verdict = "pass"

    details["leak_ratio"] = round(leak_ratio, 6)
    return MetricResult(
        name="clothing_leak",
        verdict=verdict,
        value=round(leak_ratio, 6),
        calibrated=config.calibrated,
        gating=config.gating,
        edges="inclusive",
        reasons=reasons,
        details=details,
    )
