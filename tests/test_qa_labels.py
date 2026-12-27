"""Label store: per-(image, field) merge, malformed-line tolerance, calibration exclusions (M8)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from agent.qa import (
    HumanLabel,
    MetricResult,
    append_label,
    load_labels,
    propose_calibration,
)
from agent.qa.calibrate import load_labels_detailed
from agent.qa.models import QAReport


def _lbl(sha: str = "a" * 64, **kw: str | None) -> HumanLabel:
    return HumanLabel(image_sha256=sha, image_path="x.png", **kw)  # type: ignore[arg-type]


def test_later_skin_label_does_not_erase_earlier_identity_label(tmp_path: Path) -> None:
    append_label(_lbl(identity_ok="y"), state_dir=tmp_path)
    append_label(_lbl(skin="good"), state_dir=tmp_path)
    (merged,) = load_labels(state_dir=tmp_path)
    assert merged.identity_ok == "y"
    assert merged.skin == "good"


def test_latest_non_null_wins_per_field(tmp_path: Path) -> None:
    append_label(_lbl(identity_ok="y", skin="plastic"), state_dir=tmp_path)
    append_label(_lbl(identity_ok="n"), state_dir=tmp_path)
    (merged,) = load_labels(state_dir=tmp_path)
    assert merged.identity_ok == "n"
    assert merged.skin == "plastic"


def test_unsure_is_an_explicit_value_that_supersedes(tmp_path: Path) -> None:
    append_label(_lbl(identity_ok="y"), state_dir=tmp_path)
    append_label(_lbl(identity_ok="unsure"), state_dir=tmp_path)
    (merged,) = load_labels(state_dir=tmp_path)
    assert merged.identity_ok == "unsure"


def test_history_is_kept(tmp_path: Path) -> None:
    append_label(_lbl(identity_ok="y"), state_dir=tmp_path)
    append_label(_lbl(identity_ok="n"), state_dir=tmp_path)
    loaded = load_labels_detailed(state_dir=tmp_path)
    assert [r.identity_ok for r in loaded.history["a" * 64]] == ["y", "n"]


def test_distinct_images_stay_separate(tmp_path: Path) -> None:
    append_label(_lbl("a" * 64, identity_ok="y"), state_dir=tmp_path)
    append_label(_lbl("b" * 64, identity_ok="n"), state_dir=tmp_path)
    assert {x.image_sha256: x.identity_ok for x in load_labels(state_dir=tmp_path)} == {
        "a" * 64: "y",
        "b" * 64: "n",
    }


def test_malformed_lines_are_skipped_and_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    append_label(_lbl(identity_ok="y"), state_dir=tmp_path)
    path = tmp_path / "labels.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write("{not json\n")
        f.write(json.dumps({"image_sha256": "c" * 64, "bogus": 1}) + "\n")
        f.write(json.dumps({"image_sha256": "c" * 64, "image_path": "p", "skin": "bad"}) + "\n")
        f.write("\n")
    append_label(_lbl("b" * 64, skin="good"), state_dir=tmp_path)
    with caplog.at_level(logging.WARNING):
        loaded = load_labels_detailed(state_dir=tmp_path)
    assert loaded.malformed_lines == 3
    assert loaded.malformed_line_numbers == [2, 3, 4]
    assert len(loaded.labels) == 2
    assert "malformed" in caplog.text
    assert len(load_labels(state_dir=tmp_path)) == 2


def test_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_labels(state_dir=tmp_path) == []
    assert load_labels_detailed(state_dir=tmp_path).malformed_lines == 0


def _report(sha: str, hf: MetricResult) -> QAReport:
    return QAReport(
        evaluator_version="t",
        thresholds_sha256="0" * 64,
        image_path="x.png",
        image_sha256=sha,
        wardrobe_mode="nude",
        expected_metrics=["skin_hf"],
        metrics={"skin_hf": hf},
        overall="pass",
    )


def test_hf_calibration_honours_exclude_from_calibration() -> None:
    labels = []
    reports = {}
    for i in range(12):
        sha = f"{i:064x}"
        good = i < 6
        labels.append(_lbl(sha, skin="good" if good else "plastic"))
        excluded = i in (0, 6)  # one good + one bad are JPEG controls
        reports[sha] = _report(
            sha,
            MetricResult(
                name="skin_hf",
                verdict="pass",
                value=100.0 + i if good else 10.0 + i,
                details={"exclude_from_calibration": excluded},
            ),
        )
    prop = propose_calibration(labels, reports)["skin_hf"]
    assert prop["n_pos"] == 5
    assert prop["n_neg"] == 5


def test_unsure_labels_are_excluded_from_thresholds_and_counted() -> None:
    labels = [_lbl(f"{i:064x}", skin="unsure") for i in range(4)]
    labels += [_lbl(f"{i:064x}", skin="good") for i in range(4, 8)]
    labels += [_lbl(f"{i:064x}", skin="plastic") for i in range(8, 12)]
    reports = {
        f"{i:064x}": _report(
            f"{i:064x}", MetricResult(name="skin_hf", verdict="pass", value=50.0 + i)
        )
        for i in range(12)
    }
    prop = propose_calibration(labels, reports)["skin_hf"]
    assert prop["n_pos"] == 4
    assert prop["n_neg"] == 4
    assert prop["unsure_rate"] == round(4 / 12, 4)
