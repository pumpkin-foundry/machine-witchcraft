"""M7-E: calibration is fit on even indices and measured on odd; provenance is validated."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

import qa_cli
from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    HumanLabel,
    MetricResult,
    build_qa_report,
    load_thresholds,
    propose_calibration,
)
from agent.qa.models import CalibrationProvenance, MetricThresholdConfig, QAThresholds

THRESHOLDS = load_thresholds(DEFAULT_THRESHOLDS_PATH)


def _reports_and_labels(
    pos: list[float], neg: list[float], refs: dict[int, str] | None = None
) -> tuple[list[HumanLabel], dict[str, object]]:
    thresholds, thr = THRESHOLDS
    labels: list[HumanLabel] = []
    reports: dict[str, object] = {}
    for i, (val, ok) in enumerate([(v, "y") for v in pos] + [(v, "n") for v in neg]):
        sha = f"{i:064x}"
        reports[sha] = build_qa_report(
            image_path=Path(__file__),
            image_sha256=sha,
            wardrobe_mode="nude",
            thresholds=thresholds,
            thresholds_hash=thr,
            reference_sha256=(refs or {}).get(i, "r" * 64),
            metrics={"identity": MetricResult(name="identity", verdict="pass", value=val)},
        )
        labels.append(HumanLabel(image_sha256=sha, image_path="x.png", identity_ok=ok))  # type: ignore[arg-type]
    return labels, reports


def test_thresholds_are_fit_on_even_indices_and_rates_measured_on_odd() -> None:
    pos = [0.30, 0.33, 0.35, 0.38, 0.40, 0.42, 0.45, 0.47, 0.50, 0.52, 0.55, 0.58]
    neg = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.21, 0.34, 0.36, 0.20, 0.10, 0.09]
    labels, reports = _reports_and_labels(pos, neg)
    prop = propose_calibration(labels, reports, reference_sha256="r" * 64)["identity"]  # type: ignore[arg-type]
    fit_pos = sorted(pos)[0::2]
    hold_pos, hold_neg = sorted(pos)[1::2], sorted(neg)[1::2]
    same_min = round(float(np.percentile(fit_pos, 5)), 4)
    assert prop["proposed_params"]["same_min"] == same_min
    assert prop["false_fail"] == round(sum(v < same_min for v in hold_pos) / len(hold_pos), 4)
    assert prop["false_pass"] == round(sum(v >= same_min for v in hold_neg) / len(hold_neg), 4)
    total = len(hold_pos) + len(hold_neg)
    ok = sum(v >= same_min for v in hold_pos) + sum(v < same_min for v in hold_neg)
    assert prop["holdout_agreement"] == round(ok / total, 4)


def test_a_single_sample_class_cannot_verify_itself_and_blocks() -> None:
    labels, reports = _reports_and_labels([0.5], [0.1])
    prop = propose_calibration(labels, reports, reference_sha256="r" * 64)["identity"]  # type: ignore[arg-type]
    assert prop["promotable"] is False


def test_identity_proposal_filters_labels_by_reference_sha256() -> None:
    pos = [0.5 + 0.01 * i for i in range(12)]
    neg = [0.1 + 0.005 * i for i in range(12)]
    other = {i: "o" * 64 for i in range(0, 24, 2)}  # half the reports use ANOTHER reference
    labels, reports = _reports_and_labels(pos, neg, refs=other)
    prop = propose_calibration(labels, reports, reference_sha256="r" * 64)["identity"]  # type: ignore[arg-type]
    assert prop["n_pos"] + prop["n_neg"] == 12
    assert prop["reference_sha256"] == "r" * 64


def test_mixed_references_without_a_filter_are_not_promotable() -> None:
    pos = [0.5 + 0.01 * i for i in range(12)]
    neg = [0.1 + 0.005 * i for i in range(12)]
    labels, reports = _reports_and_labels(pos, neg, refs={0: "o" * 64})
    prop = propose_calibration(labels, reports)["identity"]  # type: ignore[arg-type]
    assert prop["promotable"] is False
    assert "mixed_references" in prop["blockers"]


def test_qa_cli_calibrate_accepts_reference_sha256(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    rc = qa_cli.main(
        [
            "calibrate",
            "--reports-dir",
            str(tmp_path / "reports"),
            "--state-dir",
            str(tmp_path / "state"),
            "--reference-sha256",
            "r" * 64,
        ]
    )
    assert rc == 0


def _prov(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "n_labelled": 30,
        "n_pos": 12,
        "n_neg": 12,
        "false_fail": 0.05,
        "false_pass": 0.05,
        "holdout_agreement": 0.9,
        "ci": (0.7, 0.95),
        "labelled_at": "2026-12-14T10:00:00Z",
    }
    base.update(kw)
    return base


def test_valid_provenance_is_accepted() -> None:
    CalibrationProvenance.model_validate(_prov())


@pytest.mark.parametrize(
    "override",
    [
        {"holdout_agreement": 0.79},
        {"n_labelled": 23},  # < n_pos + n_neg
        {"ci": (0.9, 0.7)},  # unordered
        {"ci": (-0.1, 0.5)},
        {"ci": (0.5, 1.2)},
    ],
)
def test_invalid_provenance_is_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CalibrationProvenance.model_validate(_prov(**override))


def test_calibrated_gating_without_valid_provenance_is_rejected_at_load() -> None:
    with pytest.raises(ValidationError):
        MetricThresholdConfig(calibrated=True, gating=True)
    bad = {
        "schema_version": 1,
        "evaluator_version": "0.1.0",
        "metrics": {
            "skin_hf": {
                "calibrated": True,
                "gating": True,
                "provenance": _prov(holdout_agreement=0.5),
            }
        },
    }
    with pytest.raises(ValidationError):
        QAThresholds.model_validate(bad)
