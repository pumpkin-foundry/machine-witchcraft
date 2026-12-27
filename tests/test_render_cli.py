"""render_cli wiring: --qa/--no-qa, QA failure never fails the render (C1)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import render_cli
from agent.qa.evaluator import DependencyMissingError
from agent.qa.run import QABackends
from tests.test_qa_run import _backends

REPO_ROOT = Path(__file__).resolve().parent.parent
H6_RECIPE_PATH = REPO_ROOT / "recipes" / "persona1_two_stage_v1.json"


class FakeComfyUIClient:
    """Stands in for ``ComfyUIClient`` at the HTTP boundary."""

    instances: list[FakeComfyUIClient] = []

    def __init__(self) -> None:
        self.submitted: list[dict[str, Any]] = []
        self.uploads: list[Path] = []
        FakeComfyUIClient.instances.append(self)

    async def upload_image(self, path: Path) -> str:
        self.uploads.append(path)
        return path.name

    async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
        self.submitted.append(workflow)
        return f"pid_{len(self.submitted)}"

    async def wait(self, prompt_id: str) -> dict[str, Any]:
        return {
            "9": {"images": [{"filename": f"{prompt_id}.png", "subfolder": "mw", "type": "output"}]}
        }

    async def download(
        self, filename: str, subfolder: str = "", folder_type: str = "output"
    ) -> bytes:
        buf = io.BytesIO()
        arr = np.random.default_rng(3).integers(60, 200, size=(128, 128, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    async def aclose(self) -> None:
        return None


def write_recipe(tmp_path: Path, *, mutate: Any = None) -> tuple[Path, Path]:
    """Copy the shipped H6 recipe with the PuLID reference pointed at a real tmp PNG."""
    ref = tmp_path / "ref.png"
    Image.new("RGB", (64, 64), (5, 5, 5)).save(ref)
    data = json.loads(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    data["stages"][0]["pulid"]["reference_image"] = str(ref)
    if mutate is not None:
        mutate(data)
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, ref


@pytest.fixture(autouse=True)
def _fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeComfyUIClient.instances = []
    monkeypatch.setattr(render_cli, "ComfyUIClient", FakeComfyUIClient)


def _run(tmp_path: Path, recipe: Path, *extra: str) -> tuple[int, Path]:
    out = tmp_path / "out"
    rc = render_cli.main(
        ["--recipe", str(recipe), "--output-root", str(out), "--run-id", "run-a", *extra]
    )
    return rc, out / "runs" / "run-a"


def test_render_cli_qa_on_writes_qa_reports_and_records_overall_in_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)
    monkeypatch.setattr("agent.qa.run.QABackends", lambda: _backends())
    rc, run_dir = _run(tmp_path, recipe, "--qa")
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["status"] == "completed"
    assert (run_dir / "0_pose_lock.qa.json").exists()
    assert (run_dir / "1_krea_refine.qa.json").exists()
    meta = json.loads((run_dir / "0_pose_lock.meta.json").read_text(encoding="utf-8"))
    assert meta["qa"]["overall"] in ("pass", "warn", "incomplete")


def test_render_cli_missing_dependency_never_fails_render_and_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)

    def _boom(*_a: object) -> Any:
        raise DependencyMissingError("insightface not installed")

    monkeypatch.setattr(
        "agent.qa.run.QABackends",
        lambda: QABackends(detect_faces=_boom, parse_labels=_boom, detect_pose=_boom),
    )
    rc, run_dir = _run(tmp_path, recipe, "--qa")
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    report = json.loads((run_dir / "0_pose_lock.qa.json").read_text(encoding="utf-8"))
    assert report["overall"] == "incomplete"
    assert report["metrics"]["identity"]["reasons"] == ["dependency_missing"]
    meta = json.loads((run_dir / "0_pose_lock.meta.json").read_text(encoding="utf-8"))
    assert meta["qa"]["overall"] == "incomplete"
    assert (run_dir / "1_krea_refine.png").exists()


def test_render_cli_no_qa_writes_no_reports(tmp_path: Path) -> None:
    recipe, _ = write_recipe(tmp_path)
    rc, run_dir = _run(tmp_path, recipe, "--no-qa")
    assert rc == 0
    assert not list(run_dir.glob("*.qa*.json"))
    assert "qa" not in json.loads((run_dir / "0_pose_lock.meta.json").read_text(encoding="utf-8"))


def test_render_cli_qa_hook_crash_is_recorded_and_render_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)

    def _bad_hook(**_kw: object) -> Any:
        async def _hook(_p: Path, _i: int) -> None:
            raise RuntimeError("thresholds file corrupt")

        return _hook

    monkeypatch.setattr(render_cli, "make_qa_hook", _bad_hook)
    rc, run_dir = _run(tmp_path, recipe, "--qa")
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    meta = json.loads((run_dir / "1_krea_refine.meta.json").read_text(encoding="utf-8"))
    assert meta["qa"]["overall"] == "incomplete"
    assert "thresholds file corrupt" in meta["qa"]["errors"][0]


@pytest.mark.parametrize("with_controlnet", [True, False])
def test_agy_compat_flags_manifest_layout_passthrough_and_resume(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    with_controlnet: bool,
) -> None:
    """agy shape: no --run-id, pre-uploaded pose name, controlnet null, non-UUID resume id."""
    from tests.test_recipe_parity import _agy_recipe

    monkeypatch.setattr("agent.qa.run.QABackends", lambda: _backends())
    monkeypatch.setattr(render_cli, "qa_missing_dependencies", lambda **_k: [])
    ref = tmp_path / "ref.png"
    Image.new("RGB", (64, 64), (5, 5, 5)).save(ref)
    data = _agy_recipe(with_controlnet=with_controlnet, nude=True)
    data["stages"][0]["pulid"]["reference_image"] = str(ref)
    recipe = tmp_path / "agy_recipe.json"
    recipe.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "out"

    rc = render_cli.main(["--recipe", str(recipe), "--seed", "7", "--output-root", str(out)])
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    run_id = manifest["run_id"]
    assert manifest["status"] == "completed"
    assert len(run_id) == 36  # auto-generated ids stay UUID4
    run_dir = out / "runs" / run_id
    assert (run_dir / "0_pose_lock.png").exists()
    assert (run_dir / "1_krea_refine.png").exists()
    wf0 = FakeComfyUIClient.instances[-1].submitted[0]
    images = [n["inputs"]["image"] for n in wf0.values() if n.get("class_type") == "LoadImage"]
    if with_controlnet:
        assert "mw_poses/mw_0000000000000000.png" in images  # passthrough, unchanged
    submitted_before = len(FakeComfyUIClient.instances[-1].submitted)

    # Resume with the id the runner emitted: nothing is re-rendered.
    rc = render_cli.main(
        ["--recipe", str(recipe), "--output-root", str(out), "--run-id", run_id, "--resume"]
    )
    assert rc == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["run_id"] == run_id
    assert len(FakeComfyUIClient.instances[-1].submitted) == 0
    assert submitted_before == 2


def test_resume_without_run_id_is_a_usage_error(tmp_path: Path) -> None:
    recipe, _ = write_recipe(tmp_path)
    with pytest.raises(SystemExit) as exc:
        render_cli.main(["--recipe", str(recipe), "--resume"])
    assert exc.value.code == 2


def test_failure_prints_a_failed_manifest_with_error_type_only_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)

    class _Exploding(FakeComfyUIClient):
        async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
            raise RuntimeError("SECRET PROMPT TEXT must not leak")

    monkeypatch.setattr(render_cli, "ComfyUIClient", _Exploding)
    out = tmp_path / "out"
    rc = render_cli.main(
        ["--recipe", str(recipe), "--output-root", str(out), "--run-id", "run-f", "--no-qa"]
    )
    assert rc != 0
    cap = capsys.readouterr()
    manifest = json.loads(cap.out)
    assert manifest["status"] == "failed"
    assert manifest["run_id"] == "run-f"
    assert manifest["error_type"] == "RuntimeError"
    assert manifest["run_dir"] == str(out / "runs" / "run-f")
    assert "SECRET" not in cap.out
    assert "run_id=run-f run_dir=" in cap.err


def test_early_failure_with_auto_run_id_still_reports_the_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)
    rc = render_cli.main(
        ["--recipe", str(recipe), "--output-root", str(tmp_path / "o"), "--run-id", "../bad"]
    )
    assert rc != 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["status"] == "failed"
    assert manifest["error_type"] == "InvalidRunIdError"


def test_keyboard_interrupt_reports_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)

    class _Interrupting(FakeComfyUIClient):
        async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
            raise KeyboardInterrupt

    monkeypatch.setattr(render_cli, "ComfyUIClient", _Interrupting)
    rc = render_cli.main(
        [
            "--recipe",
            str(recipe),
            "--output-root",
            str(tmp_path / "o"),
            "--run-id",
            "run-i",
            "--no-qa",
        ]
    )
    assert rc == 130
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["status"] == "interrupted"
    data = json.loads((tmp_path / "o" / "runs" / "run-i" / "run.json").read_text())
    assert data["status"] == "interrupted"


_GOOD_POINTS = {
    "1": [0.5, 0.2],
    "2": [0.4, 0.2],
    "5": [0.6, 0.2],
    "8": [0.45, 0.55],
    "11": [0.55, 0.55],
}


def _skeleton_json(kind: str) -> str | None:
    base = {"id": "s", "canvas": [768, 1152], "keypoints": dict(_GOOD_POINTS)}
    if kind == "missing":
        return None
    if kind == "nan":
        base["keypoints"]["1"] = ["NaN", 0.2]  # type: ignore[assignment]
        return json.dumps(base).replace('"NaN"', "NaN")
    if kind == "out_of_range":
        base["keypoints"]["1"] = [1.7, 0.2]
    if kind == "key18":
        base["keypoints"]["18"] = [0.5, 0.5]
    if kind == "garbage":
        return "{not json"
    return json.dumps(base)


@pytest.mark.parametrize("kind", ["missing", "nan", "out_of_range", "key18", "garbage"])
def test_unusable_skeleton_refuses_the_render_before_any_submit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    skel = tmp_path / "skel.json"
    text = _skeleton_json(kind)
    if text is not None:
        skel.write_text(text, encoding="utf-8")

    def _mut(d: dict[str, Any]) -> None:
        d["skeleton"] = str(skel)

    recipe, _ = write_recipe(tmp_path, mutate=_mut)
    rc = render_cli.main(
        [
            "--recipe",
            str(recipe),
            "--output-root",
            str(tmp_path / "o"),
            "--run-id",
            "r-s",
            "--no-qa",
        ]
    )
    assert rc != 0
    assert json.loads(capsys.readouterr().out)["error_type"] == "SkeletonUnusableError"
    assert all(inst.submitted == [] for inst in FakeComfyUIClient.instances)


def test_unusable_skeleton_with_pose_screen_override_proceeds_without_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _mut(d: dict[str, Any]) -> None:
        d["skeleton"] = str(tmp_path / "does_not_exist.json")
        d["overrides"] = ["pose_screen"]

    recipe, _ = write_recipe(tmp_path, mutate=_mut)
    rc = render_cli.main(
        [
            "--recipe",
            str(recipe),
            "--output-root",
            str(tmp_path / "o"),
            "--run-id",
            "r-o",
            "--no-qa",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


def test_shipped_recipes_use_preuploaded_pose_names() -> None:
    for name in ("persona1_two_stage_v1.json", "_parity_hero5.json"):
        data = json.loads((REPO_ROOT / "recipes" / name).read_text(encoding="utf-8"))
        assert data["stages"][0]["controlnet"]["image_name"].startswith("mw_poses/")


def test_tests_never_reach_a_real_comfyui_by_default() -> None:
    import os

    assert os.environ["COMFYUI_URL"] == "http://127.0.0.1:9"


def test_auto_qa_skips_quietly_when_dependencies_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)
    monkeypatch.setattr(
        render_cli, "qa_missing_dependencies", lambda **_k: ["insightface", "onnxruntime", "torch"]
    )
    rc, run_dir = _run(tmp_path, recipe)
    assert rc == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["status"] == "completed"
    qa_lines = [ln for ln in cap.err.splitlines() if ln.startswith("[qa]")]
    assert qa_lines == [
        "[qa] skipped (missing: insightface, onnxruntime, torch); "
        "pass --qa to force, --no-qa to silence"
    ]
    assert "dependency_missing" not in cap.err  # no per-metric noise
    assert not list(run_dir.glob("*.qa*.json"))
    for stage in ("0_pose_lock", "1_krea_refine"):
        meta = json.loads((run_dir / f"{stage}.meta.json").read_text(encoding="utf-8"))
        assert meta["qa"] == {
            "status": "skipped_missing_dependencies",
            "missing": ["insightface", "onnxruntime", "torch"],
        }


def test_auto_qa_runs_when_dependencies_exist_and_prints_a_summary_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import re

    recipe, _ = write_recipe(tmp_path)
    monkeypatch.setattr(render_cli, "qa_missing_dependencies", lambda **_k: [])
    monkeypatch.setattr("agent.qa.run.QABackends", lambda: _backends())
    rc, run_dir = _run(tmp_path, recipe)
    assert rc == 0
    err = capsys.readouterr().err
    lines = [ln for ln in err.splitlines() if ln.startswith("[qa] overall=")]
    assert len(lines) == 2  # one per stage
    pattern = r"^\[qa\] overall=\w+ identity=\w+ skin_hf=\w+ leak=\w+ pose=\w+ -> .+\.qa\.json$"
    assert all(re.match(pattern, ln) for ln in lines), lines
    assert (run_dir / "0_pose_lock.qa.json").exists()


def test_stdout_is_pure_json_with_noisy_backend_in_auto_mode_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    recipe, _ = write_recipe(tmp_path)
    noisy = _backends()

    def _detect(bgr: Any) -> Any:
        sys.stdout.write("stdout noise\n")
        sys.stderr.write("stderr noise\n")
        return noisy.detect_faces(bgr)

    monkeypatch.setattr(render_cli, "qa_missing_dependencies", lambda **_k: [])
    monkeypatch.setattr(
        "agent.qa.run.QABackends",
        lambda: QABackends(
            detect_faces=_detect, parse_labels=noisy.parse_labels, detect_pose=noisy.detect_pose
        ),
    )
    rc, _ = _run(tmp_path, recipe)
    assert rc == 0
    out = capsys.readouterr().out
    manifest = json.loads(out)  # agy batch callers do exactly this
    assert manifest["run_id"] == "run-a"
    assert "noise" not in out
