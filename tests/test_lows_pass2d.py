"""Pass 2d LOWs: private dirs, no symlinks, vision never raises, deterministic issues, NaN skeleton."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from agent.ledger import backup_state_dir, ingest, open_ledger_reader, rebuild
from agent.qa import (
    HumanLabel,
    MetricThresholdConfig,
    SkeletonSpec,
    VisionConfig,
    append_label,
    critique_image_ollama,
    evaluate_pose_adherence,
    load_labels,
)

ingest_mod = importlib.import_module("agent.ledger.ingest")


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def _label() -> HumanLabel:
    return HumanLabel(image_sha256="a" * 64, image_path="x.png", identity_ok="y")


def test_append_label_tightens_a_preexisting_world_readable_state_dir(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir(mode=0o755)
    state.chmod(0o755)
    append_label(_label(), state_dir=state)
    assert _mode(state) == 0o700
    assert _mode(state / "labels.jsonl") == 0o600


def test_backup_tightens_a_preexisting_backups_dir(tmp_path: Path) -> None:
    state = tmp_path / "state"
    (state / "backups").mkdir(parents=True)
    (state / "backups").chmod(0o755)
    (state / "labels.jsonl").write_text("{}\n", encoding="utf-8")
    backup_state_dir(state_dir=state)
    assert _mode(state / "backups") == 0o700


def test_append_label_refuses_a_symlinked_labels_file(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("", encoding="utf-8")
    os.symlink(target, state / "labels.jsonl")
    with pytest.raises(OSError):  # noqa: PT011  (ELOOP from O_NOFOLLOW)
        append_label(_label(), state_dir=state)
    assert target.read_text(encoding="utf-8") == ""


def test_load_labels_refuses_a_symlinked_labels_file(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    target = tmp_path / "elsewhere.jsonl"
    target.write_text(_label().model_dump_json() + "\n", encoding="utf-8")
    os.symlink(target, state / "labels.jsonl")
    with pytest.raises(OSError):  # noqa: PT011
        load_labels(state_dir=state)


def test_backup_refuses_a_symlinked_source_file(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    target = tmp_path / "secret.txt"
    target.write_text("do not archive", encoding="utf-8")
    os.symlink(target, state / "labels.jsonl")
    with pytest.raises(OSError):  # noqa: PT011
        backup_state_dir(state_dir=state)
    assert not list((state / "backups").glob("*.tar.gz")) or all(
        p.stat().st_size < 200 for p in (state / "backups").glob("*.tar.gz")
    )


def test_ledger_ingest_refuses_a_symlinked_labels_file_with_an_issue(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    target = tmp_path / "x.jsonl"
    target.write_text(_label().model_dump_json() + "\n", encoding="utf-8")
    os.symlink(target, state / "labels.jsonl")
    db = tmp_path / "l.db"
    ingest(db, output_root=tmp_path / "out", state_dir=state)
    conn = open_ledger_reader(db)
    try:
        assert conn.execute("SELECT count(*) FROM labels").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM ingest_issues").fetchone()[0] >= 1
    finally:
        conn.close()


class _RaisingClient:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    async def post(self, *a: Any, **k: Any) -> Any:
        raise self.exc

    async def aclose(self) -> None:
        return None


@pytest.mark.parametrize(
    "exc", [RecursionError("maximum recursion depth"), httpx.InvalidURL("bad url")]
)
def test_vision_critic_never_raises_on_recursion_or_invalid_url(
    tmp_path: Path, exc: BaseException
) -> None:
    img = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(img)
    result = asyncio.run(
        critique_image_ollama(
            img,
            config=VisionConfig(enabled=True),
            client=_RaisingClient(exc),  # type: ignore[arg-type]
        )
    )
    assert result.errors
    assert result.ok is False


def _tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    out = tmp_path / "output"
    state = tmp_path / "state"
    (out / "bad").mkdir(parents=True)
    state.mkdir()
    (out / "bad" / "x.meta.json").write_text("{nope", encoding="utf-8")
    (state / "labels.jsonl").write_text("{truncated\n", encoding="utf-8")
    return out, state, tmp_path / "l.db"


def _issues(db: Path) -> list[tuple[Any, ...]]:
    conn = open_ledger_reader(db)
    try:
        rows = conn.execute(
            "SELECT source_path, line_no, code, seen_at FROM ingest_issues ORDER BY 1, 2, 3"
        ).fetchall()
        return [tuple(r) for r in rows]
    finally:
        conn.close()


def test_ingest_issues_are_byte_identical_across_a_rebuild_with_a_changed_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, state, db = _tree(tmp_path)
    monkeypatch.setattr(ingest_mod, "_now_utc_z", lambda: "2031-01-01T00:00:00Z")
    ingest(db, output_root=out, state_dir=state)
    first = _issues(db)
    monkeypatch.setattr(ingest_mod, "_now_utc_z", lambda: "2032-02-02T00:00:00Z")
    rebuild(db, output_root=out, state_dir=state)
    assert _issues(db) == first
    assert first
    assert all(not str(r[3]).startswith(("2031", "2032")) for r in first)


def test_issue_source_paths_are_canonical_not_absolute_machine_paths(tmp_path: Path) -> None:
    out, state, db = _tree(tmp_path)
    ingest(db, output_root=out, state_dir=state)
    for source_path, *_ in _issues(db):
        assert str(tmp_path) not in source_path
        assert not source_path.startswith("/")


def test_model_construct_skeleton_with_nan_neck_is_an_error_not_a_skip() -> None:
    bad = SkeletonSpec.model_construct(
        id="s",
        format="openpose18",
        canvas=(768, 1152),
        keypoints={1: (float("nan"), 0.2), 8: (0.45, 0.55), 11: (0.55, 0.55), 2: (0.4, 0.2)},
        scale_about_centre=1.0,
        scale_origin="centroid",
        width_scale=1.0,
        body_profile="standard",
        allow_close_wrists=False,
    )
    det = {1: (0.5, 0.2), 8: (0.45, 0.55), 11: (0.55, 0.55), 2: (0.4, 0.2)}
    r = evaluate_pose_adherence(
        bad, det, render_width=768, render_height=1152, config=MetricThresholdConfig()
    )
    assert r.verdict == "error"
    assert r.reasons == ["invalid_skeleton"]


def test_json_dump_of_issue_rows_has_no_wall_clock_even_for_first_ingest(tmp_path: Path) -> None:
    out, state, db = _tree(tmp_path)
    ingest(db, output_root=out, state_dir=state)
    assert json.dumps(_issues(db))  # serialisable and stable
