"""Identity metric hardening: non-finite inputs error out, missing reference never gates (H3/M5)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from agent.qa import (
    CalibrationProvenance,
    DetectedFace,
    MetricThresholdConfig,
    QAThresholds,
    evaluate_identity_from_faces,
    run_metric_safely,
)
from agent.qa.identity import cosine_similarity


def _prov(ref_sha: str | None = "ref1") -> CalibrationProvenance:
    return CalibrationProvenance(
        n_labelled=30,
        n_pos=15,
        n_neg=15,
        false_fail=0.05,
        false_pass=0.05,
        holdout_agreement=0.9,
        ci=(0.8, 0.95),
        labelled_at="2026-12-01T00:00:00Z",
        reference_sha256=ref_sha,
    )


def _cfg(ref_sha: str | None = "ref1") -> MetricThresholdConfig:
    return MetricThresholdConfig(calibrated=True, gating=True, provenance=_prov(ref_sha))


def _face(
    emb: list[float] | None = None, det: float = 0.9, bbox: tuple[float, ...] | None = None
) -> DetectedFace:
    b = bbox if bbox is not None else (0.0, 0.0, 120.0, 120.0)
    return DetectedFace(
        bbox=(b[0], b[1], b[2], b[3]),
        det_score=det,
        embedding=np.array(emb if emb is not None else [1.0, 0.0, 0.0, 0.0]),
    )


REF = np.array([1.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_cosine_similarity_rejects_non_finite_embedding(bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        cosine_similarity(np.array([bad, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="non-finite"):
        cosine_similarity(np.array([1.0, 0.0, 0.0]), np.array([bad, 0.0, 1.0]))


def test_cosine_similarity_zero_vector_raises() -> None:
    with pytest.raises(ValueError, match="zero-norm"):
        cosine_similarity(np.zeros(4), np.array([1.0, 0.0, 0.0, 0.0]))


def test_cosine_similarity_is_scale_invariant_unit_norm() -> None:
    a = np.array([3.0, 4.0, 0.0])
    assert cosine_similarity(a, a * 100.0) == 1.0


def test_identity_nan_embedding_is_error_never_same() -> None:
    face = _face([float("nan"), 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_identity_from_faces([face], REF, _cfg(), current_reference_sha256="ref1")
    result, err = run_metric_safely(
        "identity",
        lambda: evaluate_identity_from_faces([face], REF, _cfg(), current_reference_sha256="ref1"),
        config=_cfg(),
    )
    assert result.verdict == "error"
    assert err is not None


def test_identity_inf_embedding_is_error() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_identity_from_faces(
            [_face([float("inf"), 0.0, 0.0, 0.0])], REF, _cfg(), current_reference_sha256="ref1"
        )


def test_identity_nan_reference_embedding_is_error() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_identity_from_faces(
            [_face()],
            np.array([float("nan"), 0.0, 0.0, 0.0]),
            _cfg(),
            current_reference_sha256="ref1",
        )


def test_identity_zero_vector_embedding_is_error() -> None:
    with pytest.raises(ValueError, match="zero-norm"):
        evaluate_identity_from_faces(
            [_face([0.0, 0.0, 0.0, 0.0])], REF, _cfg(), current_reference_sha256="ref1"
        )


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_identity_non_finite_det_score_is_error(bad: float) -> None:
    with pytest.raises(ValueError, match="det_score"):
        evaluate_identity_from_faces([_face(det=bad)], REF, _cfg(), current_reference_sha256="ref1")


def test_identity_non_finite_bbox_is_error() -> None:
    with pytest.raises(ValueError, match="bbox"):
        evaluate_identity_from_faces(
            [_face(bbox=(0.0, 0.0, float("nan"), 120.0))],
            REF,
            _cfg(),
            current_reference_sha256="ref1",
        )


def test_identity_missing_current_reference_is_uncalibrated_never_gating() -> None:
    different = _face([0.0, 1.0, 0.0, 0.0])
    result = evaluate_identity_from_faces([different], REF, _cfg(), current_reference_sha256=None)
    assert result.calibrated is False
    assert result.gating is False
    assert result.verdict == "warn"
    assert "reference_sha256_missing" in result.reasons


def test_identity_calibrated_config_without_provenance_reference_is_uncalibrated() -> None:
    different = _face([0.0, 1.0, 0.0, 0.0])
    result = evaluate_identity_from_faces(
        [different], REF, _cfg(ref_sha=None), current_reference_sha256="ref1"
    )
    assert result.calibrated is False
    assert result.verdict == "warn"


def test_identity_matching_reference_still_gates() -> None:
    different = _face([0.0, 1.0, 0.0, 0.0])
    result = evaluate_identity_from_faces([different], REF, _cfg(), current_reference_sha256="ref1")
    assert result.calibrated is True
    assert result.verdict == "fail"


def test_thresholds_identity_calibrated_requires_reference_sha256() -> None:
    cfg_no_ref = _cfg(ref_sha=None)
    with pytest.raises(ValidationError, match="reference_sha256"):
        QAThresholds(evaluator_version="0.1.0", metrics={"identity": cfg_no_ref})
    # other metrics do not need it; identity with a sha is fine
    QAThresholds(
        evaluator_version="0.1.0",
        metrics={"identity": _cfg("abc"), "skin_hf": _cfg(ref_sha=None)},
    )
