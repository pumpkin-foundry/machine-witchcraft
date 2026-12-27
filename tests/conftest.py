import shutil
from pathlib import Path

import pytest

import agent.characters

pytest_plugins = ["tests.skip_hook_plugin"]


@pytest.fixture(autouse=True)
def _isolate_characters_from_local_overlay(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point agent.characters at a copy of the TRACKED character files only.

    A developer's gitignored ``characters/<id>.local.json`` overlay (explicit
    descriptors) would otherwise change what ``load_character`` returns, so
    tests would pass locally and behave differently in CI. Overlay behaviour is
    tested only with explicit tmp fixtures (tests/test_characters.py).
    """
    source = agent.characters.CHARACTERS_DIR
    target = tmp_path_factory.mktemp("characters")
    if source.is_dir():
        for path in source.glob("*.json"):
            if not path.name.endswith(agent.characters.LOCAL_OVERLAY_SUFFIX):
                shutil.copy(path, target / path.name)
    monkeypatch.setattr(agent.characters, "CHARACTERS_DIR", target)


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.db"
    return db_path


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def _allow_pytest_tmp_uploads(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner uploads are limited to the repo root plus MW_UPLOAD_ALLOWLIST; allow pytest's tmp."""
    monkeypatch.setenv("MW_UPLOAD_ALLOWLIST", str(tmp_path_factory.getbasetemp()))


@pytest.fixture(autouse=True)
def _never_reach_a_real_comfyui(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: a test that forgets to fake ComfyUIClient must hit a closed port, not a
    developer's live SSH-tunnelled pod on localhost:8188 (it would queue real GPU jobs)."""
    monkeypatch.setenv("COMFYUI_URL", "http://127.0.0.1:9")
