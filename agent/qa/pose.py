"""Pose skeleton spec, pre-render screen, renderer, and post-render adherence (Inc 4, spec 5.5)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.qa.models import MetricResult, MetricThresholdConfig, MetricVerdict

# Eyes/ears (14-17) are explicitly unmapped for post-render adherence (spec 5.5).
UNMAPPED_ADHERENCE_JOINTS: Final[frozenset[int]] = frozenset({14, 15, 16, 17})

# Left/right symmetric OpenPose-18 pairs for L/R-swap detection (PA-08).
_LR_SWAP_MAP: Final[dict[int, int]] = {
    2: 5,
    5: 2,
    3: 6,
    6: 3,
    4: 7,
    7: 4,
    8: 11,
    11: 8,
    9: 12,
    12: 9,
    10: 13,
    13: 10,
}

# OpenPose-18 has keypoint indices 0..17 only.
OPENPOSE18_MAX_INDEX: Final[int] = 17

# Per-keypoint horizontal widening factors of the 'wide_curvy' body profile: the factors used
# for the H6 skeleton (x' = 0.5 + (x - 0.5) * f about the canvas centre line, applied before
# scale_about_centre). Shoulders 2/5, elbows 3/6, wrists 4/7, hips 8/11, knees 9/12, ankles 10/13.
WIDE_CURVY_FACTORS: Final[dict[int, float]] = {
    2: 1.25,
    5: 1.25,
    3: 1.35,
    6: 1.35,
    4: 1.5,
    7: 1.5,
    8: 1.9,
    11: 1.9,
    9: 1.55,
    12: 1.55,
    10: 1.2,
    13: 1.2,
}

# Standard OpenPose-18 limbs (COCO-18 connectivity) for rendering.
_OPENPOSE18_LIMBS: Final[tuple[tuple[int, int, tuple[int, int, int]], ...]] = (
    (1, 2, (255, 0, 0)),
    (1, 5, (255, 85, 0)),
    (2, 3, (255, 170, 0)),
    (3, 4, (255, 255, 0)),
    (5, 6, (170, 255, 0)),
    (6, 7, (85, 255, 0)),
    (1, 8, (0, 255, 0)),
    (8, 9, (0, 255, 85)),
    (9, 10, (0, 255, 170)),
    (1, 11, (0, 255, 255)),
    (11, 12, (0, 170, 255)),
    (12, 13, (0, 85, 255)),
    (1, 0, (0, 0, 255)),
    (0, 14, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
    (0, 15, (255, 0, 255)),
    (15, 17, (255, 0, 170)),
)


class SkeletonSpec(BaseModel):
    """Canonical OpenPose-18 skeleton specification (spec 5.5, PS-02..04)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    format: Literal["openpose18"] = "openpose18"
    canvas: tuple[int, int]
    keypoints: dict[int, tuple[float, float] | None]
    scale_about_centre: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    # 'centroid' scales about the mean of the present keypoints (legacy default); 'canvas'
    # scales about the canvas centre (0.5, 0.5), which is how the H6 skeleton was drawn.
    scale_origin: Literal["centroid", "canvas"] = "centroid"
    width_scale: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    # 'wide_curvy' applies WIDE_CURVY_FACTORS (the H6 widening) before scaling.
    body_profile: Literal["standard", "wide_curvy"] = "standard"
    allow_close_wrists: bool = False

    @field_validator("canvas")
    @classmethod
    def _canvas_positive(cls, v: tuple[int, int]) -> tuple[int, int]:
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError(f"canvas must have positive width and height, got {v}")
        return v

    @field_validator("keypoints")
    @classmethod
    def _keypoints_valid(
        cls, v: dict[int, tuple[float, float] | None]
    ) -> dict[int, tuple[float, float] | None]:
        for idx, pt in v.items():
            if not 0 <= idx <= OPENPOSE18_MAX_INDEX:
                raise ValueError(
                    f"keypoint index {idx} outside openpose18 range 0-{OPENPOSE18_MAX_INDEX}"
                )
            if pt is None:
                continue
            if not all(math.isfinite(c) for c in pt):
                raise ValueError(
                    f"keypoint {idx} has non-finite coordinates {pt!r}; must be finite"
                )
            if not all(0.0 <= c <= 1.0 for c in pt):
                raise ValueError(f"keypoint {idx} coordinates {pt!r} outside normalised [0, 1]")
        return v


class PoseScreenRuleResult(BaseModel):
    """Single rule outcome from pre-render skeleton screening."""

    model_config = ConfigDict(extra="forbid")

    rule: str
    blocking: bool
    status: Literal["pass", "warn", "fail", "skip"]
    message: str = ""


class PoseScreenReport(BaseModel):
    """Complete pre-render skeleton screen report."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "warn", "fail", "skip"]
    blocking_failed: bool
    banner: str = ""
    rules: dict[str, PoseScreenRuleResult] = Field(default_factory=dict)


def effective_keypoints(spec: SkeletonSpec) -> dict[int, tuple[float, float]]:
    """Apply ``body_profile``, ``scale_about_centre`` and ``width_scale`` (PS-02..04).

    Single shared transform used by BOTH ``screen_skeleton()`` and ``render_openpose()``.
    """
    present = {idx: pt for idx, pt in spec.keypoints.items() if pt is not None}
    if not present:
        return {}
    if spec.body_profile == "wide_curvy":
        present = {
            idx: (0.5 + (x - 0.5) * WIDE_CURVY_FACTORS.get(idx, 1.0), y)
            for idx, (x, y) in present.items()
        }
    if spec.scale_origin == "canvas":
        cx, cy = 0.5, 0.5
    else:
        xs = [pt[0] for pt in present.values()]
        ys = [pt[1] for pt in present.values()]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)

    out: dict[int, tuple[float, float]] = {}
    for idx, (x, y) in present.items():
        nx = cx + (x - cx) * spec.scale_about_centre * spec.width_scale
        ny = cy + (y - cy) * spec.scale_about_centre
        out[idx] = (nx, ny)
    return out


def render_openpose(
    spec: SkeletonSpec, *, line_width: int = 4, joint_radius: int = 4
) -> Image.Image:
    """Render an OpenPose-18 skeleton PNG from ``effective_keypoints(spec)`` (PS-04)."""
    w, h = spec.canvas
    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    pts = effective_keypoints(spec)

    for a, b, color in _OPENPOSE18_LIMBS:
        if a in pts and b in pts:
            pa = (pts[a][0] * w, pts[a][1] * h)
            pb = (pts[b][0] * w, pts[b][1] * h)
            draw.line([pa, pb], fill=color, width=line_width)

    for x, y in pts.values():
        px, py = x * w, y * h
        draw.ellipse(
            [px - joint_radius, py - joint_radius, px + joint_radius, py + joint_radius],
            fill=(255, 255, 255),
        )
    return img


def screen_skeleton(
    spec: SkeletonSpec | None,
    *,
    render_width: int,
    render_height: int,
    aspect_rel_tol: float = 0.01,
    margin_min: float = 0.03,
    margin_max: float = 0.97,
    min_wrist_ratio: float = 0.60,
    min_shoulder_width: float = 0.05,
) -> PoseScreenReport:
    """Run pre-render skeleton screening rules (spec 5.5, PS-01..07).

    Only ``aspect_match`` and ``frame_margin`` are blocking.
    ``wrist_separation`` and ``head_present`` are warnings only.
    PNG-only skeletons (``spec is None``) skip the entire screen.
    """
    if spec is None:
        return PoseScreenReport(
            status="skip",
            blocking_failed=False,
            banner="pre-screen not run",
            rules={},
        )

    cw, ch = spec.canvas
    render_ar = render_width / float(render_height)
    canvas_ar = cw / float(ch)
    rel_diff = abs((render_ar / canvas_ar) - 1.0)
    aspect_ok = rel_diff <= aspect_rel_tol
    rules: dict[str, PoseScreenRuleResult] = {}

    rules["aspect_match"] = PoseScreenRuleResult(
        rule="aspect_match",
        blocking=True,
        status="pass" if aspect_ok else "fail",
        message=(
            ""
            if aspect_ok
            else (
                f"aspect ratio mismatch: render={render_width}x{render_height} ({render_ar:.4f}) "
                f"vs skeleton={cw}x{ch} ({canvas_ar:.4f}), rel_diff={rel_diff:.4f} > {aspect_rel_tol}"
            )
        ),
    )

    pts = effective_keypoints(spec)
    if not pts:
        rules["frame_margin"] = PoseScreenRuleResult(
            rule="frame_margin",
            blocking=True,
            status="skip",
            message="no keypoints present",
        )
    else:
        oob = [
            (idx, x, y)
            for idx, (x, y) in sorted(pts.items())
            # Negated in-range test: a NaN/Inf coordinate compares False and so FAILS.
            if not (margin_min <= x <= margin_max and margin_min <= y <= margin_max)
        ]
        rules["frame_margin"] = PoseScreenRuleResult(
            rule="frame_margin",
            blocking=True,
            status="pass" if not oob else "fail",
            message="" if not oob else f"keypoints outside [{margin_min}, {margin_max}]: {oob}",
        )

    # wrist_separation (PS-05/06/07): warn-only; skip if any needed keypoint is missing or shoulders degenerate.
    if not all(k in pts for k in (2, 4, 5, 7)):
        rules["wrist_separation"] = PoseScreenRuleResult(
            rule="wrist_separation",
            blocking=False,
            status="skip",
            message="missing shoulder or wrist keypoint",
        )
    else:
        sh_w = math.hypot(pts[2][0] - pts[5][0], pts[2][1] - pts[5][1])
        if sh_w < min_shoulder_width:
            rules["wrist_separation"] = PoseScreenRuleResult(
                rule="wrist_separation",
                blocking=False,
                status="skip",
                message="degenerate_shoulders",
            )
        elif spec.allow_close_wrists:
            rules["wrist_separation"] = PoseScreenRuleResult(
                rule="wrist_separation",
                blocking=False,
                status="pass",
                message="allow_close_wrists=True",
            )
        else:
            wr_d = math.hypot(pts[4][0] - pts[7][0], pts[4][1] - pts[7][1])
            ratio = wr_d / sh_w
            ok = ratio >= min_wrist_ratio
            rules["wrist_separation"] = PoseScreenRuleResult(
                rule="wrist_separation",
                blocking=False,
                status="pass" if ok else "warn",
                message=f"wrist_ratio={ratio:.3f} (min={min_wrist_ratio})",
            )

    # head_present (warn-only): nose (0) + >= 1 eye/ear (14..17).
    has_nose = 0 in pts
    has_eye_or_ear = any(k in pts for k in (14, 15, 16, 17))
    rules["head_present"] = PoseScreenRuleResult(
        rule="head_present",
        blocking=False,
        status="pass" if (has_nose and has_eye_or_ear) else "warn",
        message="" if (has_nose and has_eye_or_ear) else "head keypoints incomplete",
    )

    blocking_failed = any(r.blocking and r.status == "fail" for r in rules.values())
    if blocking_failed:
        overall: Literal["pass", "warn", "fail", "skip"] = "fail"
    elif any(r.status == "warn" for r in rules.values()):
        overall = "warn"
    else:
        overall = "pass"

    return PoseScreenReport(
        status=overall,
        blocking_failed=blocking_failed,
        banner="",
        rules=rules,
    )


def _torso_length(pts: Mapping[int, tuple[float, float]]) -> float | None:
    if 1 in pts and 8 in pts and 11 in pts:
        mid_hip_x = 0.5 * (pts[8][0] + pts[11][0])
        mid_hip_y = 0.5 * (pts[8][1] + pts[11][1])
        dist = math.hypot(pts[1][0] - mid_hip_x, pts[1][1] - mid_hip_y)
        return dist if dist > 1e-4 else None
    if 2 in pts and 8 in pts:
        dist = math.hypot(pts[2][0] - pts[8][0], pts[2][1] - pts[8][1])
        return dist if dist > 1e-4 else None
    if 5 in pts and 11 in pts:
        dist = math.hypot(pts[5][0] - pts[11][0], pts[5][1] - pts[11][1])
        return dist if dist > 1e-4 else None
    return None


def _median_clipped_error(
    ref_pts: Mapping[int, tuple[float, float]],
    det_pts: Mapping[int, tuple[float, float]],
    torso_len: float,
    *,
    swap_lr: bool,
) -> tuple[float | None, int]:
    errs: list[float] = []
    for idx, (rx, ry) in ref_pts.items():
        if idx in UNMAPPED_ADHERENCE_JOINTS:
            continue
        det_idx = _LR_SWAP_MAP.get(idx, idx) if swap_lr else idx
        if det_idx not in det_pts:
            continue
        dx, dy = det_pts[det_idx]
        norm_err = math.hypot(rx - dx, ry - dy) / torso_len
        errs.append(min(1.0, norm_err))
    if not errs:
        return None, 0
    return float(np.median(np.asarray(errs, dtype=np.float64))), len(errs)


def _skeleton_is_finite(spec: SkeletonSpec) -> bool:
    scalars = (spec.scale_about_centre, spec.width_scale, *spec.canvas)
    if not all(math.isfinite(v) and v > 0 for v in scalars):
        return False
    return all(math.isfinite(c) for pt in spec.keypoints.values() if pt is not None for c in pt)


def evaluate_pose_adherence(
    spec: SkeletonSpec | None,
    detected_keypoints: Mapping[int, tuple[float, float] | None] | None,
    *,
    render_width: int,
    render_height: int,
    config: MetricThresholdConfig,
) -> MetricResult:
    """Evaluate post-render pose adherence against ``SkeletonSpec`` (spec 5.5, PA-02/03/08)."""
    max_median_error = float(config.params.get("max_median_error", 0.25))
    min_shared_joints = int(config.params.get("min_shared_joints", 6))
    lr_swap_margin = float(config.params.get("lr_swap_margin", 0.20))
    aspect_rel_tol = float(config.params.get("aspect_rel_tol", 0.01))

    if spec is None:
        # No machine-readable skeleton (e.g. PNG-only): nothing to compare against.
        return MetricResult(
            name="pose_adherence",
            verdict="skip",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=["no_skeleton"],
            details={},
        )

    # A spec built around validation (model_construct) can carry NaN/inf; a degenerate-torso
    # skip would hide that the reference itself is invalid.
    if not _skeleton_is_finite(spec):
        return MetricResult(
            name="pose_adherence",
            verdict="error",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=["invalid_skeleton"],
            details={"error_type": "InvalidSkeleton"},
        )

    if detected_keypoints is None or not any(pt is not None for pt in detected_keypoints.values()):
        # PA-04: a skeleton exists but no pose was detected on the render. That is a failed
        # measurement (overall -> incomplete), never a silent skip and never a zero error.
        return MetricResult(
            name="pose_adherence",
            verdict="error",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=["pose_detection_failed"],
            details={"error_type": "PoseDetectionError"},
        )

    cw, ch = spec.canvas
    render_ar = render_width / float(render_height)
    canvas_ar = cw / float(ch)
    rel_diff = abs((render_ar / canvas_ar) - 1.0)
    if rel_diff > aspect_rel_tol:
        return MetricResult(
            name="pose_adherence",
            verdict="skip",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=["aspect_mismatch"],
            details={
                "render_aspect": round(render_ar, 4),
                "skeleton_aspect": round(canvas_ar, 4),
                "rel_diff": round(rel_diff, 4),
            },
        )

    ref_pts = effective_keypoints(spec)
    det_pts = {idx: pt for idx, pt in detected_keypoints.items() if pt is not None}
    torso_len = _torso_length(ref_pts)
    if torso_len is None:
        return MetricResult(
            name="pose_adherence",
            verdict="skip",
            value=None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=["degenerate_torso"],
            details={},
        )

    err_id, n_shared = _median_clipped_error(ref_pts, det_pts, torso_len, swap_lr=False)
    err_swapped, _ = _median_clipped_error(ref_pts, det_pts, torso_len, swap_lr=True)

    details: dict[str, Any] = {
        "shared_joints": n_shared,
        "torso_length": round(torso_len, 4),
        "pose_error": round(err_id, 4) if err_id is not None else None,
        "pose_error_lr_swapped": round(err_swapped, 4) if err_swapped is not None else None,
        "unmapped_joints": sorted(UNMAPPED_ADHERENCE_JOINTS),
    }

    if err_id is None or n_shared < min_shared_joints:
        return MetricResult(
            name="pose_adherence",
            verdict="warn",
            value=round(err_id, 4) if err_id is not None else None,
            calibrated=config.calibrated,
            gating=config.gating,
            edges="inclusive",
            reasons=["too_few_joints"],
            details=details,
        )

    reasons: list[str] = []
    if err_swapped is not None and err_id > 1e-6 and err_swapped < err_id * (1.0 - lr_swap_margin):
        reasons.append("lr_swapped")

    verdict: MetricVerdict
    if err_id > max_median_error:
        reasons.append("pose_error_above_threshold")
        verdict = "fail" if (config.calibrated and config.gating) else "warn"
    elif reasons:
        verdict = "warn"
    else:
        verdict = "pass"

    return MetricResult(
        name="pose_adherence",
        verdict=verdict,
        value=round(err_id, 4),
        calibrated=config.calibrated,
        gating=config.gating,
        edges="inclusive",
        reasons=reasons,
        details=details,
    )
