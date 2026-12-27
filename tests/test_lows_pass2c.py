"""Pass 2c LOWs: durable writes, typed corrupt-state errors, run_id fullmatch, qa_cli strictness."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

import qa_cli
import render_cli
from agent.comfy import ComfyUIClient
from agent.ledger import ingest, render_contact_sheet
from agent.qa import DEFAULT_THRESHOLDS_PATH, MetricResult, build_qa_report, load_thresholds
from agent.qa import write_versioned_qa_report as write_qa
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, load_lora_catalog
from agent.runner import (
    CorruptRunStateError,
    InvalidRunIdError,
    _atomic_write_bytes,
    _atomic_write_json,
    run_recipe,
    validate_run_id,
)
from tests.recipe_helpers import seed_run_json
from tests.test_runner import TEMPLATE_PATH, FakeComfyRunnerClient, _h6_recipe


def test_atomic_writes_fsync_the_file_and_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    _atomic_write_json(tmp_path / "a.json", {"x": 1})
    assert len(synced) >= 2
    synced.clear()
    _atomic_write_bytes(tmp_path / "a.png", b"abc")
    assert len(synced) >= 2
    assert (tmp_path / "a.png").read_bytes() == b"abc"
    assert not list(tmp_path.glob("*.tmp.*"))


def _call(root: Path, **kw: Any) -> Any:
    return run_recipe(
        _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=FakeComfyRunnerClient(),
        output_root=root,
        seed=1,
        run_id="r1",
        **kw,
    )


@pytest.mark.parametrize("content", ["", "{not json", '{"run_id": 3}'])
async def test_corrupt_run_json_is_a_typed_error_naming_the_file(
    tmp_path: Path, content: str
) -> None:
    seed_run_json(tmp_path, "r1", _h6_recipe())
    (tmp_path / "runs" / "r1" / "run.json").write_text(content, encoding="utf-8")
    with pytest.raises(CorruptRunStateError, match="run.json"):
        await _call(tmp_path, resume=True)


@pytest.mark.parametrize("content", ["", "garbage"])
async def test_corrupt_stage_json_is_a_typed_error_naming_the_file(
    tmp_path: Path, content: str
) -> None:
    seed_run_json(tmp_path, "r1", _h6_recipe())
    (tmp_path / "runs" / "r1" / "0_pose_lock.stage.json").write_text(content, encoding="utf-8")
    with pytest.raises(CorruptRunStateError, match="0_pose_lock.stage.json"):
        await _call(tmp_path, resume=True)


@pytest.mark.parametrize("bad", ["abc\n", "abc\r\n", "a\nb", "abc "])
def test_run_id_validation_uses_fullmatch(bad: str) -> None:
    with pytest.raises(InvalidRunIdError):
        validate_run_id(bad)


def _png(path: Path) -> Path:
    Image.new("RGB", (32, 32), (90, 90, 90)).save(path)
    return path


def test_qa_cli_single_png_requires_mode(tmp_path: Path) -> None:
    png = _png(tmp_path / "0_x.png")
    assert qa_cli.main(["evaluate", str(png)]) == 2
    assert not list(tmp_path.glob("*.qa*.json"))


def test_qa_cli_missing_reference_is_an_explicit_error_not_a_skipped_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    png = _png(tmp_path / "0_x.png")
    rc = qa_cli.main(
        ["evaluate", str(png), "--mode", "nude", "--reference", str(tmp_path / "nope.png")]
    )
    assert rc == 2
    assert "reference" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.qa*.json"))


def test_qa_cli_relative_reference_resolves_against_repo_root_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    png = _png(tmp_path / "0_x.png")
    _png(tmp_path / "ref.png")  # a decoy in the cwd
    monkeypatch.chdir(tmp_path)
    assert qa_cli.main(["evaluate", str(png), "--mode", "nude", "--reference", "ref.png"]) == 2


async def test_comfy_view_exists_uses_a_ranged_get() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        name = request.url.params["filename"]
        if name == "ok.png":
            return httpx.Response(206, content=b"\x89")
        if name == "boom.png":
            return httpx.Response(500)
        return httpx.Response(404)

    c = ComfyUIClient(base_url="http://fake", transport=httpx.MockTransport(handler))
    try:
        assert await c.view_exists("ok.png", "mw") is True
        assert await c.view_exists("gone.png", "mw") is False
        with pytest.raises(httpx.HTTPStatusError):
            await c.view_exists("boom.png", "mw")
    finally:
        await c.aclose()
    assert seen[0] == "bytes=0-0"


async def test_adapter_view_probe_never_downloads_whole_images() -> None:
    class _C:
        downloads = 0

        async def history_snapshot(self) -> dict[str, Any]:
            return {}

        async def view_exists(self, filename: str, subfolder: str, type_: str = "output") -> bool:
            return filename.endswith("_00001_.png")

        async def download(self, *a: Any) -> bytes:
            _C.downloads += 1
            return b""

    refs = await render_cli._LocalComfyAdapter(_C()).find_outputs("mw/p_0_1_ab")  # type: ignore[arg-type]
    assert [r.filename for r in refs] == ["p_0_1_ab_00001_.png"]
    assert _C.downloads == 0


def test_sheet_marks_a_bare_pass_as_advisory_when_metrics_are_uncalibrated(
    tmp_path: Path,
) -> None:
    out = tmp_path / "output"
    rd = out / "runs" / "r1"
    rd.mkdir(parents=True)
    _png(rd / "0_pose_lock.png")
    (rd / "run.json").write_text(
        json.dumps({"run_id": "r1", "recipe_sha256": "a" * 64, "status": "completed"}),
        encoding="utf-8",
    )
    (rd / "0_pose_lock.meta.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "r1",
                "stage_index": 0,
                "stage_name": "pose_lock",
                "kind": "txt2img",
                "stage_spec": {},
            }
        ),
        encoding="utf-8",
    )
    thresholds, thr = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    rep = build_qa_report(
        image_path=rd / "0_pose_lock.png",
        wardrobe_mode="nude",
        thresholds=thresholds,
        thresholds_hash=thr,
        metrics={
            n: MetricResult(name=n, verdict="pass", value=1.0)
            for n in ("identity", "skin_hf", "clothing_leak", "pose_adherence")
        },
    )
    assert rep.overall == "pass"
    write_qa(rep, rd / "0_pose_lock")
    db = tmp_path / "l.db"
    ingest(db, output_root=out, state_dir=tmp_path / "s")
    sheet = tmp_path / "s.html"
    render_contact_sheet(db, out_path=sheet)
    text = sheet.read_text(encoding="utf-8")
    assert "pass <span class='badge'>advisory/uncalibrated</span>" in text
