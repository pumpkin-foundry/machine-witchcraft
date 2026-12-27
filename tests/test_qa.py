"""Comprehensive unit tests for Machine Witchcraft QA (Inc 4, ID/HF/LK/PS/PA/AG)."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

import qa_cli
from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    IDENTITY_MODEL_NAME,
    CalibrationProvenance,
    DetectedFace,
    HumanLabel,
    MetricResult,
    MetricThresholdConfig,
    NoFaceFoundError,
    SkeletonSpec,
    aggregate_overall,
    append_label,
    build_qa_report,
    class_ids_for,
    compute_skin_hf,
    effective_keypoints,
    evaluate_clothing_leak,
    evaluate_identity_from_faces,
    evaluate_pose_adherence,
    load_bgr_image,
    load_labels,
    load_thresholds,
    propose_calibration,
    render_openpose,
    run_metric_safely,
    screen_skeleton,
    select_primary_face,
    should_short_circuit_stage0,
    write_debug_mask_overlay,
    write_versioned_qa_report,
)


def _unit_vec(angle_rad: float) -> np.ndarray[Any, Any]:
    return np.array([np.cos(angle_rad), np.sin(angle_rad), 0.0, 0.0], dtype=np.float64)


def _calibrated_prov(ref_sha: str | None = "ref_abc") -> CalibrationProvenance:
    return CalibrationProvenance(
        n_labelled=30,
        n_pos=15,
        n_neg=15,
        false_fail=0.05,
        false_pass=0.05,
        holdout_agreement=0.90,
        ci=(0.80, 0.99),
        labelled_at="2026-12-14T10:00:00+00:00",
        reference_sha256=ref_sha,
    )


def _sample_skeleton(
    *,
    width_scale: float = 1.0,
    scale_about_centre: float = 1.0,
    allow_close_wrists: bool = False,
) -> SkeletonSpec:
    return SkeletonSpec(
        id="pose_test",
        canvas=(768, 1152),
        scale_about_centre=scale_about_centre,
        width_scale=width_scale,
        body_profile="wide_curvy" if width_scale > 1.0 else "standard",
        allow_close_wrists=allow_close_wrists,
        keypoints={
            0: (0.50, 0.14),  # nose
            1: (0.50, 0.22),  # neck
            2: (0.40, 0.24),  # r_shoulder
            3: (0.35, 0.38),  # r_elbow
            4: (0.30, 0.50),  # r_wrist
            5: (0.60, 0.24),  # l_shoulder
            6: (0.65, 0.38),  # l_elbow
            7: (0.70, 0.50),  # l_wrist
            8: (0.44, 0.50),  # r_hip
            9: (0.44, 0.72),  # r_knee
            10: (0.44, 0.90),  # r_ankle
            11: (0.56, 0.50),  # l_hip
            12: (0.56, 0.72),  # l_knee
            13: (0.56, 0.90),  # l_ankle
            14: (0.48, 0.12),  # r_eye
            15: (0.52, 0.12),  # l_eye
            16: (0.45, 0.13),  # r_ear
            17: (0.55, 0.13),  # l_ear
        },
    )


# --- AG-01..04: Thresholds & aggregation -----------------------------------


def test_default_thresholds_load_and_all_start_uncalibrated() -> None:
    thresholds, sha = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    assert len(sha) == 64
    for name, cfg in thresholds.metrics.items():
        assert cfg.calibrated is False, f"{name} must start uncalibrated"
        assert cfg.gating is False, f"{name} must start non-gating"


def test_calibrated_true_without_provenance_rejected() -> None:
    with pytest.raises(ValidationError, match="CalibrationProvenance"):
        MetricThresholdConfig(calibrated=True, gating=False)


def test_gating_true_while_uncalibrated_rejected() -> None:
    with pytest.raises(ValidationError, match="gating=True"):
        MetricThresholdConfig(calibrated=False, gating=True)


def test_aggregate_overall_precedence_and_vlm_invariance() -> None:
    expected = ("identity", "skin_hf")
    pass_m = MetricResult(name="identity", verdict="pass")
    warn_m = MetricResult(name="skin_hf", verdict="warn")
    err_m = MetricResult(name="skin_hf", verdict="error")
    gating_fail = MetricResult(name="identity", verdict="fail", calibrated=True, gating=True)
    uncal_fail = MetricResult(name="identity", verdict="fail", calibrated=False, gating=False)
    skip_a = MetricResult(name="identity", verdict="skip")
    skip_b = MetricResult(name="skin_hf", verdict="skip")

    # fail (calibrated & gating) > incomplete > warn > pass
    assert aggregate_overall({"identity": gating_fail, "skin_hf": err_m}, expected) == "fail"
    assert aggregate_overall({"identity": pass_m, "skin_hf": err_m}, expected) == "incomplete"
    assert aggregate_overall({"identity": pass_m}, expected) == "incomplete"  # missing expected
    assert aggregate_overall({"identity": skip_a, "skin_hf": skip_b}, expected) == "incomplete"
    assert aggregate_overall({"identity": uncal_fail, "skin_hf": pass_m}, expected) == "warn"
    assert aggregate_overall({"identity": pass_m, "skin_hf": warn_m}, expected) == "warn"
    assert (
        aggregate_overall(
            {"identity": pass_m, "skin_hf": MetricResult(name="skin_hf", verdict="pass")}, expected
        )
        == "pass"
    )


def test_run_metric_safely_catches_errors_but_propagates_cancelled() -> None:
    cfg = MetricThresholdConfig()

    def _boom() -> MetricResult:
        raise RuntimeError("parser exploded")

    res, err = run_metric_safely("clothing_leak", _boom, config=cfg)
    assert res.verdict == "error"
    assert err is not None
    assert "RuntimeError" in err

    def _cancel() -> MetricResult:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        run_metric_safely("identity", _cancel, config=cfg)


# --- ID-01..ID-14: Identity ------------------------------------------------


def test_identity_model_constant_is_buffalo_l_only() -> None:
    assert IDENTITY_MODEL_NAME == "buffalo_l"


def test_identity_boundary_edges_inclusive_and_float32_safe() -> None:
    ref = np.array([1.0, 0.0], dtype=np.float64)
    cfg = MetricThresholdConfig(
        calibrated=True,
        gating=True,
        params={"same_min": 0.32, "different_max": 0.20, "min_face_px": 80},
        provenance=_calibrated_prov("ref1"),
    )

    def _face_with_dot(dot: float) -> DetectedFace:
        vec = np.array([dot, np.sqrt(max(0.0, 1.0 - dot * dot))], dtype=np.float32)
        return DetectedFace(bbox=(10.0, 10.0, 130.0, 130.0), det_score=0.9, embedding=vec)

    r_same = evaluate_identity_from_faces(
        [_face_with_dot(0.32)], ref, cfg, current_reference_sha256="ref1"
    )
    assert r_same.details["classification"] == "SAME"
    assert r_same.verdict == "pass"
    assert "blind_to_morph" in r_same.limitations

    r_unc_hi = evaluate_identity_from_faces(
        [_face_with_dot(0.3199)], ref, cfg, current_reference_sha256="ref1"
    )
    assert r_unc_hi.details["classification"] == "UNCERTAIN"
    assert r_unc_hi.verdict == "warn"

    r_diff = evaluate_identity_from_faces(
        [_face_with_dot(0.20)], ref, cfg, current_reference_sha256="ref1"
    )
    assert r_diff.details["classification"] == "DIFFERENT"
    assert r_diff.verdict == "fail"

    r_unc_lo = evaluate_identity_from_faces(
        [_face_with_dot(0.2001)], ref, cfg, current_reference_sha256="ref1"
    )
    assert r_unc_lo.details["classification"] == "UNCERTAIN"


def test_identity_no_face_raises_and_multiple_faces_caps_at_warn() -> None:
    ref = _unit_vec(0.0)
    cfg = MetricThresholdConfig(calibrated=True, gating=True, provenance=_calibrated_prov("ref1"))
    with pytest.raises(NoFaceFoundError):
        evaluate_identity_from_faces([], ref, cfg, current_reference_sha256="ref1")

    small_good = DetectedFace(
        bbox=(0.0, 0.0, 100.0, 100.0), det_score=0.9, embedding=_unit_vec(0.0)
    )
    big_bad = DetectedFace(bbox=(0.0, 0.0, 140.0, 140.0), det_score=0.9, embedding=_unit_vec(1.5))
    res = evaluate_identity_from_faces(
        [small_good, big_bad], ref, cfg, current_reference_sha256="ref1"
    )
    assert res.details["face_count"] == 2
    assert res.verdict == "warn"
    assert "multiple_faces" in res.reasons


def test_identity_tie_break_is_order_independent() -> None:
    f1 = DetectedFace(bbox=(10.0, 10.0, 110.0, 110.0), det_score=0.85, embedding=_unit_vec(0.0))
    f2 = DetectedFace(bbox=(50.0, 10.0, 150.0, 110.0), det_score=0.95, embedding=_unit_vec(1.0))
    f3 = DetectedFace(bbox=(5.0, 10.0, 105.0, 110.0), det_score=0.95, embedding=_unit_vec(0.5))
    rng = random.Random(42)
    for _ in range(50):
        lst = [f1, f2, f3]
        rng.shuffle(lst)
        assert select_primary_face(lst) is f3  # highest det_score (0.95), then lowest x1 (5.0)


def test_identity_small_face_and_stage0_short_circuit_all_guards() -> None:
    ref = _unit_vec(0.0)
    cfg = MetricThresholdConfig(
        calibrated=True,
        gating=True,
        params={"same_min": 0.32, "different_max": 0.20, "min_face_px": 80},
        provenance=_calibrated_prov("ref1"),
    )
    tiny = DetectedFace(bbox=(0.0, 0.0, 60.0, 60.0), det_score=0.9, embedding=_unit_vec(1.5))
    r_tiny = evaluate_identity_from_faces([tiny], ref, cfg, current_reference_sha256="ref1")
    assert r_tiny.verdict == "warn"
    assert "small_face" in r_tiny.reasons
    assert not should_short_circuit_stage0(r_tiny, current_reference_sha256="ref1")

    big_diff = DetectedFace(bbox=(0.0, 0.0, 120.0, 120.0), det_score=0.9, embedding=_unit_vec(1.5))
    r_diff = evaluate_identity_from_faces([big_diff], ref, cfg, current_reference_sha256="ref1")
    assert should_short_circuit_stage0(r_diff, current_reference_sha256="ref1")
    assert not should_short_circuit_stage0(
        r_diff, current_reference_sha256="ref1", continue_on_identity_fail=True
    )
    # Reference SHA mismatch reverts calibrated to False (ID-14) and blocks short-circuit.
    r_mismatch = evaluate_identity_from_faces([big_diff], ref, cfg, current_reference_sha256="ref2")
    assert r_mismatch.calibrated is False
    assert not should_short_circuit_stage0(r_mismatch, current_reference_sha256="ref2")


def test_load_bgr_image_handles_l_rgba_and_16bit(tmp_path: Path) -> None:
    # RGB red pixel -> BGR (0, 0, 255) (ID-12).
    p_rgb = tmp_path / "rgb.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(p_rgb)
    bgr = load_bgr_image(p_rgb)
    assert bgr.shape == (8, 8, 3)
    assert tuple(int(x) for x in bgr[0, 0]) == (0, 0, 255)

    # Grayscale L & RGBA
    p_l = tmp_path / "l.png"
    Image.new("L", (8, 8), 120).save(p_l)
    assert load_bgr_image(p_l).shape == (8, 8, 3)

    p_rgba = tmp_path / "rgba.png"
    Image.new("RGBA", (8, 8), (10, 20, 30, 128)).save(p_rgba)
    assert load_bgr_image(p_rgba).shape == (8, 8, 3)

    # 16-bit PNG scaled properly (not silently clipped to 255).
    p_16 = tmp_path / "i16.png"
    arr16 = np.full((8, 8), 32768, dtype=np.uint16)
    Image.fromarray(arr16, mode="I;16").save(p_16)
    bgr16 = load_bgr_image(p_16)
    assert 120 <= int(bgr16[0, 0, 0]) <= 135


# --- HF-01..HF-18: Masked skin HF ------------------------------------------


def test_skin_hf_lossy_jpeg_warned_and_excluded_from_calibration() -> None:
    rng = np.random.default_rng(7)
    img = rng.normal(128.0, 6.0, size=(200, 200, 3)).clip(0, 255).astype(np.uint8)
    mask = np.ones((200, 200), dtype=np.bool_)
    cfg = MetricThresholdConfig(params={"lo": 5.0, "hi": 5000.0, "canonical_short_edge": 200})

    res = compute_skin_hf(img, mask, source_format="JPEG", wardrobe_mode="nude", config=cfg)
    assert res.verdict == "warn"
    assert "lossy_source" in res.reasons
    assert res.details["exclude_from_calibration"] is True


def test_skin_hf_below_canonical_resolution_warns_and_does_not_upscale() -> None:
    rng = np.random.default_rng(11)
    img = rng.normal(128.0, 4.0, size=(512, 768, 3)).clip(0, 255).astype(np.uint8)
    mask = np.ones((512, 768), dtype=np.bool_)
    cfg = MetricThresholdConfig(params={"lo": 5.0, "hi": 5000.0, "canonical_short_edge": 768})

    res = compute_skin_hf(img, mask, source_format="PNG", wardrobe_mode="nude", config=cfg)
    assert res.details["native_short_edge"] == 512
    assert res.details["scale_factor"] == 1.0
    assert "below_canonical_resolution" in res.reasons


def test_skin_hf_grain_positive_control_does_not_pass() -> None:
    """HF-03: uniform white noise (grain) has high grain_hf/skin_hf_masked -> warn, never pass."""
    rng = np.random.default_rng(99)
    grain = rng.normal(128.0, 4.0, size=(256, 256)).clip(0, 255)
    mask = np.ones((256, 256), dtype=np.bool_)
    cfg = MetricThresholdConfig(
        params={"lo": 10.0, "hi": 1000.0, "grain_ratio_max": 0.50, "canonical_short_edge": 256}
    )

    res = compute_skin_hf(grain, mask, source_format="PNG", wardrobe_mode="nude", config=cfg)
    assert res.verdict != "pass"
    assert "grain_dominated" in res.reasons


def test_skin_hf_small_mask_skip_clothed_vs_warn_nude() -> None:
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    tiny_mask = np.zeros((200, 200), dtype=np.bool_)
    tiny_mask[10:20, 10:20] = True
    cfg = MetricThresholdConfig(params={"canonical_short_edge": 200})

    r_clothed = compute_skin_hf(
        img, tiny_mask, source_format="PNG", wardrobe_mode="clothed", config=cfg
    )
    assert r_clothed.verdict == "skip"

    r_nude = compute_skin_hf(img, tiny_mask, source_format="PNG", wardrobe_mode="nude", config=cfg)
    assert r_nude.verdict == "warn"
    assert "nude_but_no_skin_found" in r_nude.reasons


def test_write_debug_mask_overlay_creates_png(tmp_path: Path) -> None:
    src = tmp_path / "src.png"
    Image.new("RGB", (64, 64), (180, 140, 120)).save(src)
    raw = np.zeros((64, 64), dtype=np.bool_)
    raw[10:50, 10:50] = True
    eroded = np.zeros((64, 64), dtype=np.bool_)
    eroded[15:45, 15:45] = True
    out = write_debug_mask_overlay(src, raw, eroded, tmp_path / "debug.png")
    assert out.exists()


# --- LK-01..LK-12: Clothing leak -------------------------------------------


_FASHN_ID2LABEL: dict[int, str] = {
    0: "background",
    1: "top",
    2: "hair",
    3: "pants",
    4: "dress",
    5: "skirt",
    6: "scarf",
    7: "belt",
    16: "torso",
    17: "jewelry",
}


def test_clothing_leak_excludes_belt_and_jewelry_and_reports_belt_px() -> None:
    """LK-03: pearl waist chain parsed as belt or jewelry is NOT a clothing leak."""
    lmap = np.zeros((100, 100), dtype=np.int32)
    lmap[20:80, 20:80] = 16  # torso
    lmap[50:55, 25:75] = 7  # belt (pearl waist chain)
    lmap[30:35, 40:60] = 17  # jewelry
    cfg = MetricThresholdConfig(calibrated=True, gating=True, provenance=_calibrated_prov(None))

    res = evaluate_clothing_leak(lmap, _FASHN_ID2LABEL, wardrobe_mode="nude", config=cfg)
    assert res.verdict == "pass"
    assert res.value == 0.0
    assert res.details["belt_px"] == 5 * 50


def test_clothing_leak_nude_draped_skips_and_reports_drape_coverage() -> None:
    lmap = np.zeros((100, 100), dtype=np.int32)
    lmap[20:80, 20:80] = 4  # dress
    cfg = MetricThresholdConfig()

    res = evaluate_clothing_leak(lmap, _FASHN_ID2LABEL, wardrobe_mode="nude_draped", config=cfg)
    assert res.verdict == "skip"
    assert res.details["drape_coverage"] > 0.5


def test_clothing_leak_no_torso_errors_and_torso_absorbed_warns_or_fails() -> None:
    cfg = MetricThresholdConfig(calibrated=True, gating=True, provenance=_calibrated_prov(None))
    empty = np.zeros((100, 100), dtype=np.int32)
    r_err = evaluate_clothing_leak(empty, _FASHN_ID2LABEL, wardrobe_mode="nude", config=cfg)
    assert r_err.verdict == "error"
    assert "no_torso" in r_err.reasons

    # Torso completely absorbed into dress (LK-08): ratio = 1.0, never NaN.
    absorbed = np.zeros((100, 100), dtype=np.int32)
    absorbed[20:80, 20:80] = 4  # dress
    r_abs = evaluate_clothing_leak(absorbed, _FASHN_ID2LABEL, wardrobe_mode="nude", config=cfg)
    assert r_abs.value == 1.0
    assert r_abs.verdict == "fail"
    assert "torso_absorbed" in r_abs.reasons
    assert "mode_mismatch_draped?" in r_abs.reasons


def test_clothing_leak_unknown_class_name_raises() -> None:
    with pytest.raises(ValueError, match="unknown parser class"):
        class_ids_for({0: "background", 1: "unknown_only"}, ("top",), strict=True)


# --- PS-01..PS-07 & PA-02/03/08: Pose screen & adherence -------------------


def test_pose_screen_aspect_match_relative_tolerance() -> None:
    spec = _sample_skeleton()
    assert not screen_skeleton(spec, render_width=768, render_height=1160).blocking_failed
    bad = screen_skeleton(spec, render_width=768, render_height=1170)
    assert bad.blocking_failed
    assert bad.rules["aspect_match"].status == "fail"


def test_pose_screen_scale_about_centre_and_width_scale_shared_with_render() -> None:
    base = _sample_skeleton(width_scale=1.0)
    wide = _sample_skeleton(width_scale=1.3)
    assert render_openpose(base).tobytes() != render_openpose(wide).tobytes()
    assert effective_keypoints(wide)[2][0] < effective_keypoints(base)[2][0]

    pushed_out = _sample_skeleton(scale_about_centre=1.4)
    rep = screen_skeleton(pushed_out, render_width=768, render_height=1152)
    assert rep.blocking_failed
    assert rep.rules["frame_margin"].status == "fail"


def test_pose_screen_png_only_skips_with_banner() -> None:
    rep = screen_skeleton(None, render_width=768, render_height=1152)
    assert rep.status == "skip"
    assert rep.banner == "pre-screen not run"
    assert not rep.blocking_failed


def test_pose_adherence_detects_lr_swap_and_skips_aspect_mismatch() -> None:
    spec = _sample_skeleton()
    cfg = MetricThresholdConfig()
    # Aspect mismatch -> skip
    r_ar = evaluate_pose_adherence(
        spec, spec.keypoints, render_width=1024, render_height=1024, config=cfg
    )
    assert r_ar.verdict == "skip"
    assert "aspect_mismatch" in r_ar.reasons

    # L/R swapped detection -> lr_swapped warning
    swapped = dict(spec.keypoints)
    for a, b in ((2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13)):
        swapped[a], swapped[b] = spec.keypoints[b], spec.keypoints[a]
    r_sw = evaluate_pose_adherence(spec, swapped, render_width=768, render_height=1152, config=cfg)
    assert "lr_swapped" in r_sw.reasons


# --- Calibration & CLI tests -----------------------------------------------


def test_versioned_report_write_and_calibration_proposal_and_cli(tmp_path: Path) -> None:
    thresholds, thr_sha = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    reports_dir = tmp_path / "runs"
    state_dir = tmp_path / "state"

    for i in range(12):
        img = tmp_path / f"pos_{i}.png"
        Image.new("RGB", (16, 16), (i, 100, 100)).save(img)
        rep = build_qa_report(
            image_path=img,
            wardrobe_mode="nude",
            thresholds=thresholds,
            thresholds_hash=thr_sha,
            reference_sha256="r" * 64,
            metrics={
                "identity": MetricResult(name="identity", verdict="pass", value=0.45 + 0.01 * i),
                "skin_hf": MetricResult(name="skin_hf", verdict="pass", value=40.0 + i),
                "clothing_leak": MetricResult(name="clothing_leak", verdict="pass", value=0.01),
                "pose_adherence": MetricResult(name="pose_adherence", verdict="pass", value=0.08),
            },
        )
        v_path, l_path = write_versioned_qa_report(rep, reports_dir / f"pos_{i}")
        assert v_path.exists()
        assert l_path.exists()
        append_label(
            HumanLabel(
                image_sha256=rep.image_sha256,
                image_path=str(img),
                identity_ok="y",
                skin="good",
                underwear_or_clothing_leak="n",
                pose_followed="y",
            ),
            state_dir=state_dir,
        )

    for i in range(12):
        img = tmp_path / f"neg_{i}.png"
        Image.new("RGB", (16, 16), (200 + i, 10, 10)).save(img)
        rep = build_qa_report(
            image_path=img,
            wardrobe_mode="nude",
            thresholds=thresholds,
            thresholds_hash=thr_sha,
            reference_sha256="r" * 64,
            metrics={
                "identity": MetricResult(name="identity", verdict="warn", value=0.10 + 0.005 * i),
                "skin_hf": MetricResult(name="skin_hf", verdict="warn", value=250.0 + i),
                "clothing_leak": MetricResult(name="clothing_leak", verdict="warn", value=0.25),
                "pose_adherence": MetricResult(name="pose_adherence", verdict="warn", value=0.60),
            },
        )
        write_versioned_qa_report(rep, reports_dir / f"neg_{i}")
        append_label(
            HumanLabel(
                image_sha256=rep.image_sha256,
                image_path=str(img),
                identity_ok="n",
                skin="over-textured",
                underwear_or_clothing_leak="y",
                pose_followed="n",
            ),
            state_dir=state_dir,
        )

    labels = load_labels(state_dir=state_dir)
    assert len(labels) == 24

    reports_by_sha = {
        r.image_sha256: r
        for r in (
            qa_cli.QAReport.model_validate_json(p.read_text(encoding="utf-8"))
            for p in reports_dir.glob("*.qa.json")
        )
    }
    proposal = propose_calibration(labels, reports_by_sha, reference_sha256="r" * 64)
    assert proposal["identity"]["promotable"] is True
    assert proposal["clothing_leak"]["promotable"] is True
    # The [lo, hi] band is FIT on the even-indexed good values (40..50) and MEASURED on the odd
    # (41..51): 51 falls outside, so the honest holdout false_fail (1/6) blocks promotion.
    assert proposal["skin_hf"]["promotable"] is False
    assert any(b.startswith("false_fail") for b in proposal["skin_hf"]["blockers"])
    assert proposal["pose_adherence"]["promotable"] is True

    # CLI smoke: check-thresholds & calibrate exit 0 and print valid JSON.
    assert qa_cli.main(["check-thresholds"]) == 0
    assert (
        qa_cli.main(["calibrate", "--reports-dir", str(reports_dir), "--state-dir", str(state_dir)])
        == 0
    )
    # Ensure configs/qa_thresholds.json was NOT mutated by calibrate.
    assert (
        json.loads(DEFAULT_THRESHOLDS_PATH.read_text(encoding="utf-8"))["metrics"]["identity"][
            "calibrated"
        ]
        is False
    )
