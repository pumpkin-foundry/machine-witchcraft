"""State files are private: 0700 dirs, 0600 files; backup writes locally and uploads nothing."""

from __future__ import annotations

import os
import stat
import tarfile
from pathlib import Path

import pytest

from agent.ledger import backup_state_dir
from agent.qa import HumanLabel, append_label


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


@pytest.fixture(autouse=True)
def _permissive_umask() -> object:
    old = os.umask(0o000)
    yield None
    os.umask(old)


def _label() -> HumanLabel:
    return HumanLabel(image_sha256="a" * 64, image_path="x.png", identity_ok="y")


def test_append_label_creates_state_dir_0700_and_file_0600(tmp_path: Path) -> None:
    state = tmp_path / "state"
    path = append_label(_label(), state_dir=state)
    assert _mode(state) == 0o700
    assert _mode(path) == 0o600


def test_append_label_tightens_existing_world_readable_labels_file(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    path = state / "labels.jsonl"
    path.write_text("", encoding="utf-8")
    path.chmod(0o644)
    append_label(_label(), state_dir=state)
    assert _mode(path) == 0o600


def test_backup_archive_is_0600_in_0700_dir(tmp_path: Path) -> None:
    state = tmp_path / "state"
    append_label(_label(), state_dir=state)
    archive = backup_state_dir(state_dir=state)
    assert _mode(archive) == 0o600
    assert _mode(archive.parent) == 0o700
    with tarfile.open(archive) as tar:
        assert "labels.jsonl" in tar.getnames()


def test_backup_twice_in_one_second_does_not_overwrite(tmp_path: Path) -> None:
    state = tmp_path / "state"
    append_label(_label(), state_dir=state)
    a = backup_state_dir(state_dir=state)
    b = backup_state_dir(state_dir=state)
    assert a != b
    assert a.exists()
    assert b.exists()


def test_backup_does_not_touch_the_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("backup_state_dir must not open sockets")

    monkeypatch.setattr(socket, "socket", boom)
    state = tmp_path / "state"
    append_label(_label(), state_dir=state)
    backup_state_dir(state_dir=state)
