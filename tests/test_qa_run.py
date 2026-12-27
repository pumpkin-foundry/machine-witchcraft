"""C1 QA wiring: PNG -> evaluate_image -> qa.json -> ledger, faked ONLY at the model-call boundary."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

import qa_cli
import render_cli
from agent.garment_regions import FASHN_PROFILE
from agent.ledger import ingest, open_ledger_reader
from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    DetectedFace,
    MetricThresholdConfig,
    QAReport,
    QAThresholds,
    SkeletonSpec,
    effective_keypoints,
    load_thresholds,
)
from agent.qa.evaluator import DependencyMissingError, run_metric_safely
from agent.qa.run import QABackends, evaluate_image, make_qa_hook, stage_pngs

ID2LABEL = dict(FASHN_PROFILE.id2label)
CLASS = {name: cid for cid, name in ID2LABEL.items()}
SIZE = 128


def _unit_at_dot(dot: float) -> NDArray[np.float64]:
    """Unit vector whose dot product with e0 is exactly ``dot``."""
    v = np.zeros(512, dtype=np.float64)
    v[0] = dot
    v[1] = math.sqrt(1.0 - dot * dot)
    return v


_REF_EMB = np.zeros(512, dtype=np.float64)
_REF_EMB[0] = 1.0


def _face(emb: NDArray[np.float64]) -> DetectedFace:
    return DetectedFace(
        bbox=(10.0, 10.0, 90.0, 110.0),
        det_score=0.99,
        embedding=emb,
        kps=((30.0, 40.0), (70.0, 40.0), (50.0, 55.0), (35.0, 80.0), (65.0, 80.0)),
    )


def _write_pngs(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    render = tmp_path / "0_pose_lock.png"
    arr = rng.integers(60, 200, size=(SIZE, SIZE, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(render)
    ref = tmp_path / "ref.png"
    Image.new("RGB", (SIZE, SIZE), (5, 5, 5)).save(ref)
    return render, ref


def _fake_detect(dot: float) -> Any:
    def _detect(bgr: NDArray[np.uint8]) -> list[DetectedFace]:
        # The reference image is near-black; the render is noise. Fake the model call only.
        if float(bgr.mean()) < 20.0:
            return [_face(_REF_EMB)]
        return [_face(_unit_at_dot(dot))]

    return _detect


def _painted_labels(*, leak_px: int) -> tuple[NDArray[np.uint8], dict[int, str]]:
    labels = np.zeros((SIZE, SIZE), dtype=np.uint8)
    labels[20:100, 30:100] = CLASS["torso"]
    labels[20:100, 10:30] = CLASS["arms"]
    labels[100:128, 40:80] = CLASS["legs"]
    if leak_px:
        labels[30 : 30 + leak_px, 40:100] = CLASS["top"]
    return labels, ID2LABEL


def _backends(dot: float = 0.9, leak_px: int = 0, pose: Any = None) -> QABackends:
    return QABackends(
        detect_faces=_fake_detect(dot),
        parse_labels=lambda _p: _painted_labels(leak_px=leak_px),
        detect_pose=pose or (lambda _p: None),
    )


def _skeleton() -> SkeletonSpec:
    pts: dict[int, tuple[float, float] | None] = {
        0: (0.5, 0.1),
        1: (0.5, 0.2),
        2: (0.4, 0.2),
        3: (0.35, 0.35),
        4: (0.3, 0.5),
        5: (0.6, 0.2),
        6: (0.65, 0.35),
        7: (0.7, 0.5),
        8: (0.45, 0.55),
        9: (0.44, 0.75),
        10: (0.43, 0.95),
        11: (0.55, 0.55),
        12: (0.56, 0.75),
        13: (0.57, 0.95),
    }
    return SkeletonSpec(id="t", canvas=(SIZE, SIZE), keypoints=pts)


def _thresholds() -> QAThresholds:
    return load_thresholds(DEFAULT_THRESHOLDS_PATH)[0]


def test_evaluate_image_runs_all_four_metrics_with_fakes_at_the_model_boundary(
    tmp_path: Path,
) -> None:
    render, ref = _write_pngs(tmp_path)
    spec = _skeleton()
    det: dict[int, tuple[float, float] | None] = dict(effective_keypoints(spec))
    report = evaluate_image(
        render,
        mode="nude",
        thresholds=_thresholds(),
        reference=ref,
        skeleton=spec,
        backends=_backends(dot=0.9, pose=lambda _p: det),
    )
    assert set(report.metrics) == {"identity", "skin_hf", "clothing_leak", "pose_adherence"}
    ident = report.metrics["identity"]
    assert ident.value == pytest.approx(0.9)
    assert ident.verdict == "pass"
    assert ident.calibrated is False  # advisory: shipped thresholds are uncalibrated
    assert report.metrics["skin_hf"].value is not None
    assert report.metrics["clothing_leak"].verdict == "pass"
    assert report.metrics["clothing_leak"].details["torso_px"] == 80 * 70
    assert report.metrics["pose_adherence"].verdict == "pass"
    assert report.reference_sha256 is not None
    assert report.errors == []


def test_evaluate_image_clothing_leak_is_detected_from_painted_fashn_labels(
    tmp_path: Path,
) -> None:
    render, ref = _write_pngs(tmp_path)
    report = evaluate_image(
        render,
        mode="nude",
        thresholds=_thresholds(),
        reference=ref,
        backends=_backends(leak_px=30),
    )
    leak = report.metrics["clothing_leak"]
    assert "clothing_leak_detected" in leak.reasons
    assert leak.verdict == "warn"  # uncalibrated metrics are advisory, never fail
    assert report.overall != "pass"


def test_evaluate_image_missing_dependency_is_error_dependency_missing_never_pass(
    tmp_path: Path,
) -> None:
    render, ref = _write_pngs(tmp_path)

    def _boom(*_a: object) -> Any:
        raise DependencyMissingError("insightface not installed")

    be = QABackends(detect_faces=_boom, parse_labels=_boom, detect_pose=_boom)
    report = evaluate_image(
        render,
        mode="nude",
        thresholds=_thresholds(),
        reference=ref,
        skeleton=_skeleton(),
        backends=be,
    )
    for name in ("identity", "skin_hf", "clothing_leak", "pose_adherence"):
        assert report.metrics[name].verdict == "error"
        assert report.metrics[name].reasons == ["dependency_missing"]
    assert report.overall == "incomplete"
    assert len(report.errors) == 4


def test_evaluate_image_unexpected_metric_exception_is_isolated(tmp_path: Path) -> None:
    render, ref = _write_pngs(tmp_path)

    def _bad(_p: Path) -> Any:
        raise ValueError("model exploded")

    be = QABackends(detect_faces=_fake_detect(0.9), parse_labels=_bad, detect_pose=lambda _p: None)
    report = evaluate_image(
        render, mode="nude", thresholds=_thresholds(), reference=ref, backends=be
    )
    assert report.metrics["identity"].verdict == "pass"
    assert report.metrics["skin_hf"].reasons == ["ValueError"]
    assert report.overall == "incomplete"


def test_evaluate_image_without_reference_skips_identity(tmp_path: Path) -> None:
    render, _ = _write_pngs(tmp_path)
    report = evaluate_image(render, mode="clothed", thresholds=_thresholds(), backends=_backends())
    assert report.metrics["identity"].verdict == "skip"
    assert report.metrics["identity"].reasons == ["no_reference"]


def test_run_metric_safely_maps_dependency_missing_reason() -> None:
    def _fn() -> Any:
        raise DependencyMissingError("x")

    res, err = run_metric_safely("identity", _fn, config=MetricThresholdConfig())
    assert res.reasons == ["dependency_missing"]
    assert err is not None
    assert "DependencyMissingError" in err


async def test_png_to_qa_json_to_ledger_integration(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    run_id = str(uuid.uuid4())
    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True)
    render, ref = _write_pngs(run_dir)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "recipe_name": "r",
                "recipe_sha256": "a" * 64,
                "character_id": "c",
                "wardrobe_mode": "nude",
                "created_at": "2026-12-14T10:00:00Z",
                "status": "completed",
            }
        ),
        encoding="utf-8",
    )
    hook = make_qa_hook(mode="nude", reference=ref, skeleton=None, backends=_backends(dot=0.9))
    report = await hook(render, 0)
    assert isinstance(report, QAReport)
    assert (run_dir / "0_pose_lock.qa.json").exists()
    assert list(run_dir.glob("0_pose_lock.qa.0.1.0.*.json"))

    db = tmp_path / "ledger.db"
    stats = ingest(db, output_root=output_root, state_dir=tmp_path / "state")
    assert stats.qa_reports >= 1
    conn = open_ledger_reader(db)
    try:
        rows = {
            r["metric"]: r
            for r in conn.execute("SELECT m.metric, m.verdict, m.value FROM qa_metrics m")
        }
    finally:
        conn.close()
    assert rows["identity"]["verdict"] == "pass"
    assert rows["identity"]["value"] == pytest.approx(0.9)
    assert rows["pose_adherence"]["verdict"] == "skip"


def test_qa_cli_evaluate_png_writes_versioned_report_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    render, ref = _write_pngs(tmp_path)
    monkeypatch.setattr("agent.qa.run.QABackends", lambda: _backends())
    rc = qa_cli.main(["evaluate", str(render), "--mode", "nude", "--reference", str(ref)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["overall"] in ("pass", "warn", "incomplete")
    assert "identity" in out[0]["advisory"]
    assert (tmp_path / "0_pose_lock.qa.json").exists()


def test_qa_cli_evaluate_run_dir_uses_run_json_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "runs" / "abc"
    run_dir.mkdir(parents=True)
    render, _ = _write_pngs(run_dir)
    (run_dir / "run.json").write_text(json.dumps({"wardrobe_mode": "nude"}), encoding="utf-8")
    monkeypatch.setattr("agent.qa.run.QABackends", lambda: _backends())
    assert qa_cli.main(["evaluate", str(run_dir)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 1
    assert out[0]["metrics"]["clothing_leak"] == "pass"  # nude mode came from run.json
    assert stage_pngs(run_dir) == [render]


def test_qa_cli_evaluate_missing_target_exits_2(tmp_path: Path) -> None:
    assert qa_cli.main(["evaluate", str(tmp_path / "nope.png")]) == 2


def test_render_cli_parser_qa_is_auto_by_default_and_accepts_both_flags() -> None:
    parser = render_cli.build_parser()
    assert parser.parse_args(["--recipe", "r.json"]).qa is None  # auto
    assert parser.parse_args(["--recipe", "r.json", "--qa"]).qa is True
    assert parser.parse_args(["--recipe", "r.json", "--no-qa"]).qa is False


def test_qa_missing_dependencies_probes_without_importing(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    from agent.qa.run import qa_missing_dependencies

    present = {"mediapipe"}
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name in present else None,
    )
    assert qa_missing_dependencies(skeleton_present=True) == [
        "insightface",
        "onnxruntime",
        "torch",
        "torchvision",
        "transformers",
    ]
    present.update({"insightface", "onnxruntime", "torch", "torchvision", "transformers"})
    assert qa_missing_dependencies(skeleton_present=True) == []
    present.discard("mediapipe")
    assert qa_missing_dependencies(skeleton_present=False) == []  # no skeleton: no pose dep
    assert qa_missing_dependencies(skeleton_present=True) == ["mediapipe"]
