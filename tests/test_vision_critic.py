"""Tests for the advisory Vision Critic (Inc 6, spec 5.6, VC-05, VC-08, GR-20)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    MetricResult,
    VisionConfig,
    VisionCritique,
    build_qa_report,
    check_display_reliability,
    cohens_kappa_with_ci,
    critique_image_ollama,
    load_thresholds,
)


def test_vision_config_defaults_off_and_schema_forbids_identity_score() -> None:
    cfg = VisionConfig()
    assert cfg.enabled is False  # GR-20

    # Schema deliberately omits any identity score (spec 5.6) and uses extra="forbid".
    assert not any("identity" in k for k in VisionCritique.model_fields)
    with pytest.raises(ValidationError):
        VisionCritique(
            face_looks_pasted_or_mismatched=False,
            skin_plastic_1_to_10=3,
            hands_defective=False,
            body_matches_brief=True,
            identity_score=9,  # type: ignore[call-arg]
        )


@pytest.mark.parametrize(
    "metrics",
    [
        {
            "identity": MetricResult(name="identity", verdict="pass", value=0.5),
            "skin_hf": MetricResult(name="skin_hf", verdict="pass", value=50.0),
            "clothing_leak": MetricResult(name="clothing_leak", verdict="skip"),
            "pose_adherence": MetricResult(name="pose_adherence", verdict="pass", value=0.1),
        },
        {
            "identity": MetricResult(name="identity", verdict="warn", value=0.25),
            "skin_hf": MetricResult(name="skin_hf", verdict="pass", value=50.0),
            "clothing_leak": MetricResult(name="clothing_leak", verdict="skip"),
            "pose_adherence": MetricResult(name="pose_adherence", verdict="pass", value=0.1),
        },
        {
            "identity": MetricResult(name="identity", verdict="error"),
            "skin_hf": MetricResult(name="skin_hf", verdict="pass", value=50.0),
            "clothing_leak": MetricResult(name="clothing_leak", verdict="skip"),
            "pose_adherence": MetricResult(name="pose_adherence", verdict="pass", value=0.1),
        },
    ],
)
def test_overall_invariant_to_vlm_output(tmp_path: Path, metrics: dict[str, MetricResult]) -> None:
    """VC-05: overall(report_with_vlm) == overall(report_without_vlm) for every fixture."""
    img = tmp_path / "x.png"
    Image.new("RGB", (16, 16), (100, 100, 100)).save(img)
    thresholds, thr_sha = load_thresholds(DEFAULT_THRESHOLDS_PATH)

    r_without = build_qa_report(
        image_path=img,
        wardrobe_mode="clothed",
        thresholds=thresholds,
        thresholds_hash=thr_sha,
        metrics=metrics,
        vlm=None,
    )
    r_with = build_qa_report(
        image_path=img,
        wardrobe_mode="clothed",
        thresholds=thresholds,
        thresholds_hash=thr_sha,
        metrics=metrics,
        vlm=VisionCritique(
            face_looks_pasted_or_mismatched=True,
            skin_plastic_1_to_10=10,
            hands_defective=True,
            body_matches_brief=False,
            clothing_artifact=True,
            notes="catastrophic VLM opinion must NEVER flip overall",
        ).model_dump(mode="json"),
    )
    assert r_with.overall == r_without.overall


def test_display_reliability_bar_enforces_n_npos_and_kappa_ci() -> None:
    """VC-08: requires n >= 30, n_pos >= 10, and kappa lower 95% CI >= 0.30."""
    # Strong agreement with 15 positives and 25 negatives (n=40) -> displayable.
    y_true = [True] * 15 + [False] * 25
    y_pred = [True] * 14 + [False] + [False] * 24 + [True]
    ok = check_display_reliability(y_true, y_pred)
    assert ok["displayable"] is True
    assert ok["ci"][0] >= 0.30

    # Too few samples (n=20) -> blocked even with perfect agreement.
    too_small = check_display_reliability([True] * 10 + [False] * 10, [True] * 10 + [False] * 10)
    assert too_small["displayable"] is False
    assert any("n=20" in b for b in too_small["blockers"])

    # Too few positives (n_pos=5, n=35) -> blocked.
    few_pos = check_display_reliability([True] * 5 + [False] * 30, [True] * 5 + [False] * 30)
    assert few_pos["displayable"] is False
    assert any("n_pos=5" in b for b in few_pos["blockers"])

    # Chance agreement -> kappa ~ 0 -> blocked.
    kappa, lo, _ = cohens_kappa_with_ci(
        [True, False] * 20,
        [True, True, False, False] * 10,
    )
    assert kappa == 0.0
    assert lo < 0.30


async def test_critique_image_ollama_parses_structured_json_and_sets_think_false(
    tmp_path: Path,
) -> None:
    img = tmp_path / "sample.png"
    Image.new("RGB", (16, 16), (120, 100, 90)).save(img)

    captured_body: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        critique = {
            "face_looks_pasted_or_mismatched": False,
            "skin_plastic_1_to_10": 2,
            "hands_defective": False,
            "body_matches_brief": True,
            "clothing_artifact": False,
            "notes": "natural matte pores",
        }
        return httpx.Response(200, json={"message": {"content": json.dumps(critique)}})

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        res = await critique_image_ollama(img, config=VisionConfig(enabled=True), client=client)

    assert captured_body["think"] is False
    assert res.skin_plastic_1_to_10 == 2
    assert res.notes == "natural matte pores"
