"""SkeletonSpec validation + non-finite-safe pre-render screen + wide_curvy profile (H8, PS-09/10)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from agent.qa import SkeletonSpec, effective_keypoints, render_openpose, screen_skeleton

# Normalised copy of the H6 'sway' skeleton (pixel coordinates / 768x1152 canvas).
_SWAY_PX: dict[int, tuple[float, float]] = {
    0: (384, 170),
    14: (368, 150),
    15: (400, 150),
    16: (345, 168),
    17: (423, 168),
    1: (384, 262),
    2: (310, 272),
    5: (458, 286),
    3: (250, 175),
    4: (340, 122),
    6: (522, 420),
    7: (448, 598),
    8: (348, 606),
    11: (440, 614),
    9: (350, 826),
    10: (322, 1046),
    12: (441, 830),
    13: (437, 1050),
}
_WIDEN = {2: 1.25, 5: 1.25, 3: 1.35, 6: 1.35, 4: 1.5, 7: 1.5, 8: 1.9, 11: 1.9, 9: 1.55}
_WIDEN.update({12: 1.55, 10: 1.2, 13: 1.2})


def _spec(**over: Any) -> SkeletonSpec:
    data: dict[str, Any] = {
        "id": "pose_t",
        "canvas": (768, 1152),
        "keypoints": {0: (0.5, 0.2), 1: (0.5, 0.3), 4: (0.4, 0.4), 7: (0.6, 0.4)},
    }
    data.update(over)
    return SkeletonSpec.model_validate(data)


def test_skeleton_rejects_nan_keypoint_coordinate() -> None:
    with pytest.raises(ValidationError, match="finite"):
        _spec(keypoints={4: (float("nan"), 0.5)})


def test_skeleton_rejects_inf_keypoint_coordinate() -> None:
    with pytest.raises(ValidationError, match="finite"):
        _spec(keypoints={4: (0.5, float("inf"))})


def test_skeleton_rejects_keypoint_index_18_and_negative() -> None:
    with pytest.raises(ValidationError, match="0-17"):
        _spec(keypoints={18: (0.5, 0.5)})
    with pytest.raises(ValidationError, match="0-17"):
        _spec(keypoints={-1: (0.5, 0.5)})


def test_skeleton_rejects_json_key_18() -> None:
    raw = json.dumps({"id": "p", "canvas": [768, 1152], "keypoints": {"18": [0.5, 0.5]}})
    with pytest.raises(ValidationError, match="0-17"):
        SkeletonSpec.model_validate_json(raw)


@pytest.mark.parametrize("pt", [(1.4, 0.5), (-0.1, 0.5), (0.5, 1.0001), (0.5, -0.0001)])
def test_skeleton_rejects_out_of_range_coordinates(pt: tuple[float, float]) -> None:
    with pytest.raises(ValidationError, match=r"\[0, 1\]"):
        _spec(keypoints={4: pt})


def test_skeleton_accepts_boundary_coordinates_and_null_keypoints() -> None:
    spec = _spec(keypoints={4: (0.0, 1.0), 7: None})
    assert spec.keypoints[4] == (0.0, 1.0)


@pytest.mark.parametrize("canvas", [(0, 1152), (768, 0), (-1, 5)])
def test_skeleton_rejects_non_positive_canvas(canvas: tuple[int, int]) -> None:
    with pytest.raises(ValidationError, match="canvas"):
        _spec(canvas=canvas)


@pytest.mark.parametrize("field", ["width_scale", "scale_about_centre"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_skeleton_rejects_non_finite_or_non_positive_scales(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        _spec(**{field: bad})


def test_screen_treats_non_finite_effective_keypoint_as_blocking_fail() -> None:
    # model_construct bypasses validation: the screen itself must still fail closed.
    bad = SkeletonSpec.model_construct(
        id="p",
        format="openpose18",
        canvas=(768, 1152),
        keypoints={4: (float("nan"), 0.5), 7: (0.5, 0.5)},
        scale_about_centre=1.0,
        width_scale=1.0,
        body_profile="standard",
        scale_origin="centroid",
        allow_close_wrists=False,
    )
    rep = screen_skeleton(bad, render_width=768, render_height=1152)
    assert rep.blocking_failed
    assert rep.rules["frame_margin"].status == "fail"


def test_screen_out_of_frame_wrist_after_scaling_still_blocks() -> None:
    spec = _spec(keypoints={4: (0.9, 0.5), 7: (0.5, 0.5)}, scale_about_centre=1.4)
    rep = screen_skeleton(spec, render_width=768, render_height=1152)
    assert rep.blocking_failed


def test_width_scale_widens_and_rejects_nothing_extra() -> None:
    base = effective_keypoints(_spec())
    wide = effective_keypoints(_spec(width_scale=1.3))
    assert abs(wide[4][0] - 0.5) > abs(base[4][0] - 0.5)
    assert wide[4][1] == base[4][1]


def test_width_scale_round_trips_through_json() -> None:
    spec = _spec(width_scale=1.3, body_profile="wide_curvy")
    again = SkeletonSpec.model_validate_json(spec.model_dump_json())
    assert again == spec
    assert again.width_scale == 1.3


def test_wide_curvy_profile_reproduces_h6_widened_skeleton() -> None:
    w, h = 768, 1152
    kp = {i: (x / w, y / h) for i, (x, y) in _SWAY_PX.items()}
    spec = _spec(
        canvas=(w, h),
        keypoints=kp,
        body_profile="wide_curvy",
        scale_about_centre=0.87,
        scale_origin="canvas",
    )
    eff = effective_keypoints(spec)
    cx, cy = 384.0, 576.0
    for idx, (x, y) in _SWAY_PX.items():
        wx = 384 + (x - 384) * _WIDEN[idx] if idx in _WIDEN else x
        want = (cx + (wx - cx) * 0.87, cy + (y - cy) * 0.87)
        got = (eff[idx][0] * w, eff[idx][1] * h)
        assert math.isclose(got[0], want[0], abs_tol=1e-6), idx
        assert math.isclose(got[1], want[1], abs_tol=1e-6), idx


def test_standard_profile_is_not_widened_and_render_differs_from_wide_curvy() -> None:
    std = _spec(body_profile="standard")
    wide = _spec(body_profile="wide_curvy")
    assert effective_keypoints(std)[4] != effective_keypoints(wide)[4]
    assert render_openpose(std).tobytes() != render_openpose(wide).tobytes()


def test_scale_origin_defaults_to_centroid() -> None:
    assert _spec().scale_origin == "centroid"
