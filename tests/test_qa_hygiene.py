"""M1-D / M4-D: QA must not corrupt stdout, download on a billed pod, hang, or hold up the GPU."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import render_cli
from agent.qa import identity
from agent.qa.evaluator import DependencyMissingError
from agent.qa.run import QABackends, make_qa_hook
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, load_lora_catalog
from agent.runner import run_recipe
from tests.test_qa_run import _backends
from tests.test_render_cli import FakeComfyUIClient, write_recipe
from tests.test_runner import TEMPLATE_PATH, FakeComfyRunnerClient, _h6_recipe


@pytest.fixture(autouse=True)
def _fake_comfy_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(render_cli, "ComfyUIClient", FakeComfyUIClient)


def _fake_insightface(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    class _Face:
        bbox = np.array([0.0, 0.0, 10.0, 10.0])
        det_score = 0.9
        embedding = np.ones(4)
        kps = None

    class FaceAnalysis:
        def __init__(self, **kw: Any) -> None:
            seen["kwargs"] = kw
            sys.stdout.write("model download progress 50%\n")  # insightface prints like this

        def prepare(self, **kw: Any) -> None:
            sys.stdout.write("set det-size: (640, 640)\n")

        def get(self, _bgr: Any) -> list[_Face]:
            return [_Face()]

    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = FaceAnalysis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", types.ModuleType("insightface"))
    monkeypatch.setitem(sys.modules, "insightface.app", app)
    identity.reset_face_analysis_cache()


def _models(root: Path) -> Path:
    d = root / "models" / "buffalo_l"
    d.mkdir(parents=True)
    (d / "det_10g.onnx").write_bytes(b"x")
    return root


def test_face_analysis_construction_prints_go_to_stderr_not_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}
    _fake_insightface(monkeypatch, seen)
    monkeypatch.setenv("MW_INSIGHTFACE_ROOT", str(_models(tmp_path / "root")))
    try:
        identity.detect_faces_buffalo_l(np.zeros((8, 8, 3), dtype=np.uint8))
    finally:
        identity.reset_face_analysis_cache()
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "model download progress" in cap.err
    assert seen["kwargs"]["root"] == str(tmp_path / "root")


def test_missing_models_raise_dependency_missing_instead_of_downloading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}
    _fake_insightface(monkeypatch, seen)
    monkeypatch.setenv("MW_INSIGHTFACE_ROOT", str(tmp_path / "empty"))
    monkeypatch.delenv("MW_ALLOW_DOWNLOADS", raising=False)
    try:
        with pytest.raises(DependencyMissingError, match="MW_ALLOW_DOWNLOADS"):
            identity.detect_faces_buffalo_l(np.zeros((8, 8, 3), dtype=np.uint8))
        assert "kwargs" not in seen  # never even constructed (no download attempt)
        monkeypatch.setenv("MW_ALLOW_DOWNLOADS", "1")
        identity.detect_faces_buffalo_l(np.zeros((8, 8, 3), dtype=np.uint8))
        assert "kwargs" in seen
    finally:
        identity.reset_face_analysis_cache()


def test_render_cli_stdout_is_exactly_one_json_manifest_even_if_a_backend_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe, _ = write_recipe(tmp_path)
    noisy = _backends()

    def _detect(bgr: Any) -> Any:
        sys.stdout.write("provider: CPUExecutionProvider\nmore noise without newline")
        return noisy.detect_faces(bgr)

    monkeypatch.setattr(
        "agent.qa.run.QABackends",
        lambda: QABackends(
            detect_faces=_detect, parse_labels=noisy.parse_labels, detect_pose=noisy.detect_pose
        ),
    )
    rc = render_cli.main(
        ["--recipe", str(recipe), "--output-root", str(tmp_path / "o"), "--run-id", "r-q", "--qa"]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert len(cap.out.strip().splitlines()) == 1
    assert json.loads(cap.out)["run_id"] == "r-q"
    assert "provider: CPUExecutionProvider" in cap.err


def _call(root: Path, client: FakeComfyRunnerClient, **kw: Any) -> Any:
    return run_recipe(
        _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=root,
        seed=1,
        run_id="r1",
        **kw,
    )


class _OrderClient(FakeComfyRunnerClient):
    def __init__(self, log: list[str], stage1_sent: asyncio.Event | None = None) -> None:
        super().__init__()
        self.log = log
        self.stage1_sent = stage1_sent

    async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
        stage = workflow["9"]["inputs"]["filename_prefix"].split("_")[-3]
        self.log.append("submit:" + stage)
        if stage == "1" and self.stage1_sent is not None:
            self.stage1_sent.set()
        return await super().submit(workflow, client_id=client_id)


async def test_slow_qa_does_not_delay_the_next_stage_submit_when_no_short_circuit_is_possible(
    tmp_path: Path,
) -> None:
    log: list[str] = []
    gate = asyncio.Event()

    async def hook(_p: Path, idx: int) -> None:
        log.append(f"qa-start:{idx}")
        if idx == 0:
            await gate.wait()
        log.append(f"qa-end:{idx}")

    stage1_sent = asyncio.Event()

    async def release() -> None:
        await stage1_sent.wait()
        gate.set()

    task = asyncio.create_task(release())
    manifest = await _call(
        tmp_path,
        _OrderClient(log, stage1_sent),
        qa_hook=hook,
        can_short_circuit=False,
        qa_timeout_s=10.0,
    )
    await task
    assert manifest.status == "completed"
    assert log.index("submit:1") < log.index("qa-end:0")  # stage 1 went out while QA(0) was slow
    assert "qa-end:0" in log
    assert "qa-end:1" in log  # and every QA finished before run_recipe returned


async def test_qa_stays_sequential_when_the_short_circuit_can_fire(tmp_path: Path) -> None:
    log: list[str] = []

    async def hook(_p: Path, idx: int) -> None:
        log.append(f"qa-start:{idx}")
        await asyncio.sleep(0.02)
        log.append(f"qa-end:{idx}")

    await _call(tmp_path, _OrderClient(log), qa_hook=hook, can_short_circuit=True)
    assert log.index("qa-end:0") < log.index("submit:1")


async def test_qa_timeout_is_recorded_and_the_render_continues(tmp_path: Path) -> None:
    async def hook(_p: Path, idx: int) -> None:
        await asyncio.sleep(30)

    t0 = time.monotonic()
    manifest = await _call(tmp_path, FakeComfyRunnerClient(), qa_hook=hook, qa_timeout_s=0.05)
    assert time.monotonic() - t0 < 5
    assert manifest.status == "completed"
    meta = json.loads((tmp_path / "runs" / "r1" / "0_pose_lock.meta.json").read_text())
    assert meta["qa"]["overall"] == "incomplete"
    assert meta["qa"]["errors"] == ["qa_timeout"]


async def test_background_qa_failure_never_fails_the_render(tmp_path: Path) -> None:
    async def hook(_p: Path, idx: int) -> None:
        raise RuntimeError("model exploded")

    manifest = await _call(tmp_path, FakeComfyRunnerClient(), qa_hook=hook, can_short_circuit=False)
    assert manifest.status == "completed"
    meta = json.loads((tmp_path / "runs" / "r1" / "1_krea_refine.meta.json").read_text())
    assert meta["qa"]["overall"] == "incomplete"


def test_qa_worker_is_a_daemon_thread_so_a_stuck_model_cannot_block_exit(
    tmp_path: Path,
) -> None:
    png = tmp_path / "0_x.png"
    Image.new("RGB", (32, 32), (90, 90, 90)).save(png)
    release = threading.Event()
    threading.Timer(4.0, release.set).start()  # cleanup so the test process is never stuck

    def _stuck(_bgr: Any) -> Any:
        release.wait()
        return []

    hook = make_qa_hook(
        mode="clothed",
        reference=png,
        skeleton=None,
        backends=QABackends(
            detect_faces=_stuck,
            parse_labels=_backends().parse_labels,
            detect_pose=lambda _p: None,
        ),
    )

    async def _go() -> None:
        await asyncio.wait_for(hook(png, 0), timeout=0.1)

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(_go())  # asyncio.run would join a to_thread worker for ~4 s
    assert time.monotonic() - t0 < 2.0
    release.set()


def test_render_cli_qa_timeout_flag_is_accepted() -> None:
    args = render_cli.build_parser().parse_args(["--recipe", "r.json", "--qa-timeout", "5"])
    assert args.qa_timeout == 5.0
    assert FakeComfyUIClient is not None
