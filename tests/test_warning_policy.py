"""Meta-tests: forgotten awaits must fail the run (CI-05).

A never-awaited coroutine is reported at garbage-collection time, so pytest
surfaces it as PytestUnraisableExceptionWarning rather than RuntimeWarning.
The sandbox below uses the repo's real ``filterwarnings`` list.
"""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _repo_filterwarnings() -> list[str]:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return list(cfg["tool"]["pytest"]["ini_options"]["filterwarnings"])


def _run_sandbox(tmp_path: Path, test_source: str) -> subprocess.CompletedProcess[str]:
    ini = ["[pytest]", "asyncio_mode = auto", "filterwarnings ="]
    ini += [f"    {w}" for w in _repo_filterwarnings()]
    (tmp_path / "pytest.ini").write_text("\n".join(ini) + "\n", encoding="utf-8")
    (tmp_path / "test_sandbox.py").write_text(test_source, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


_SYNC_FORGOT_AWAIT = """
async def work() -> int:
    return 1


def test_forgets_await() -> None:
    work()
"""

_ASYNC_FORGOT_AWAIT = """
async def work() -> int:
    return 1


async def test_forgets_await() -> None:
    work()
"""

_CLEAN = """
async def work() -> int:
    return 1


async def test_awaits() -> None:
    assert await work() == 1
"""


@pytest.mark.parametrize("source", [_SYNC_FORGOT_AWAIT, _ASYNC_FORGOT_AWAIT], ids=["sync", "async"])
def test_unawaited_coroutine_fails_the_run(tmp_path: Path, source: str) -> None:
    proc = _run_sandbox(tmp_path, source)
    assert proc.returncode == 1, proc.stdout + proc.stderr


def test_sandbox_with_proper_await_passes(tmp_path: Path) -> None:
    proc = _run_sandbox(tmp_path, _CLEAN)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_repo_filterwarnings_name_all_three_error_categories() -> None:
    fw = _repo_filterwarnings()
    assert "error::RuntimeWarning" in fw
    assert "error::pytest.PytestUnraisableExceptionWarning" in fw
    assert "error::pytest.PytestUnhandledThreadExceptionWarning" in fw
