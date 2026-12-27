"""Pose detection failure is an error (PA-04) and overall aggregation is fail-closed (AG-01/02)."""

from __future__ import annotations

import itertools

import pytest

from agent.qa import (
    MetricResult,
    MetricThresholdConfig,
    SkeletonSpec,
    aggregate_overall,
    evaluate_pose_adherence,
)
from agent.qa.models import MetricVerdict

EXPECTED = ("identity", "skin_hf", "clothing_leak", "pose_adherence")
VERDICTS: tuple[MetricVerdict, ...] = ("pass", "warn", "fail", "skip", "error")


def _spec() -> SkeletonSpec:
    return SkeletonSpec.model_validate(
        {
            "id": "p",
            "canvas": (768, 1152),
            "keypoints": {
                1: (0.5, 0.3),
                2: (0.4, 0.3),
                5: (0.6, 0.3),
                8: (0.45, 0.6),
                11: (0.55, 0.6),
            },
        }
    )


def _m(name: str, verdict: MetricVerdict, *, cal: bool = False, gate: bool = False) -> MetricResult:
    return MetricResult(name=name, verdict=verdict, calibrated=cal, gating=gate)


# --- PA-04 -------------------------------------------------------------------


def test_pose_adherence_detection_none_is_error_not_skip() -> None:
    res = evaluate_pose_adherence(
        _spec(), None, render_width=768, render_height=1152, config=MetricThresholdConfig()
    )
    assert res.verdict == "error"
    assert res.reasons == ["pose_detection_failed"]
    assert res.value is None


def test_pose_adherence_empty_detection_is_error() -> None:
    res = evaluate_pose_adherence(
        _spec(), {}, render_width=768, render_height=1152, config=MetricThresholdConfig()
    )
    assert res.verdict == "error"


def test_pose_adherence_all_null_detection_is_error() -> None:
    res = evaluate_pose_adherence(
        _spec(),
        {1: None, 2: None},
        render_width=768,
        render_height=1152,
        config=MetricThresholdConfig(),
    )
    assert res.verdict == "error"


def test_pose_adherence_no_skeleton_is_still_skip() -> None:
    res = evaluate_pose_adherence(
        None, {1: (0.5, 0.3)}, render_width=768, render_height=1152, config=MetricThresholdConfig()
    )
    assert res.verdict == "skip"


def test_pose_detection_error_makes_overall_incomplete() -> None:
    pose = evaluate_pose_adherence(
        _spec(), None, render_width=768, render_height=1152, config=MetricThresholdConfig()
    )
    metrics = {n: _m(n, "pass") for n in EXPECTED[:-1]}
    metrics["pose_adherence"] = pose
    assert aggregate_overall(metrics, EXPECTED) == "incomplete"


# --- AG-01 / AG-02 ------------------------------------------------------------


def test_aggregate_incomplete_when_all_gating_metrics_skip_even_if_others_pass() -> None:
    metrics = {
        "identity": _m("identity", "skip", cal=True, gate=True),
        "skin_hf": _m("skin_hf", "pass"),
        "clothing_leak": _m("clothing_leak", "pass"),
        "pose_adherence": _m("pose_adherence", "pass"),
    }
    assert aggregate_overall(metrics, EXPECTED) == "incomplete"


def test_aggregate_incomplete_when_all_expected_skip_despite_extra_passing_metric() -> None:
    metrics = {n: _m(n, "skip") for n in EXPECTED}
    metrics["extra_unexpected"] = _m("extra_unexpected", "pass")
    assert aggregate_overall(metrics, EXPECTED) == "incomplete"


def test_aggregate_partial_skip_with_pass_is_still_pass() -> None:
    metrics = {
        "identity": _m("identity", "pass"),
        "skin_hf": _m("skin_hf", "pass"),
        "clothing_leak": _m("clothing_leak", "skip"),  # legitimately skipped when clothed
        "pose_adherence": _m("pose_adherence", "skip"),  # no skeleton
    }
    assert aggregate_overall(metrics, EXPECTED) == "pass"


def test_aggregate_gating_skip_with_other_gating_pass_is_not_incomplete() -> None:
    metrics = {
        "identity": _m("identity", "pass", cal=True, gate=True),
        "skin_hf": _m("skin_hf", "skip", cal=True, gate=True),
        "clothing_leak": _m("clothing_leak", "pass"),
        "pose_adherence": _m("pose_adherence", "pass"),
    }
    assert aggregate_overall(metrics, EXPECTED) == "pass"


def test_aggregate_missing_expected_metric_is_incomplete() -> None:
    metrics = {n: _m(n, "pass") for n in EXPECTED[:-1]}
    assert aggregate_overall(metrics, EXPECTED) == "incomplete"


def test_aggregate_empty_metrics_is_incomplete() -> None:
    assert aggregate_overall({}, EXPECTED) == "incomplete"


@pytest.mark.parametrize("calibrated", [False, True])
def test_aggregate_truth_table_invariants(calibrated: bool) -> None:
    for combo in itertools.product(VERDICTS, repeat=len(EXPECTED)):
        metrics = {
            n: _m(n, v, cal=calibrated, gate=calibrated)
            for n, v in zip(EXPECTED, combo, strict=True)
        }
        overall = aggregate_overall(metrics, EXPECTED)
        if calibrated and "fail" in combo:
            assert overall == "fail", combo
        elif "error" in combo or all(v == "skip" for v in combo):
            assert overall == "incomplete", combo
        elif overall == "pass":
            assert all(v in ("pass", "skip") for v in combo), combo
            assert any(v == "pass" for v in combo), combo
        if all(v == "skip" for v in combo):
            assert overall != "pass"
