"""Meta-tests for the Iron Gate itself (Inc 0, matrix rows CI-*)."""

import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parent.parent


def _norm(req: str) -> str:
    return re.sub(r"\s+", "", req).lower()


def _requirements_txt_set() -> set[str]:
    reqs: set[str] = set()
    for raw in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            reqs.add(_norm(line))
    return reqs


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_requirements_txt_matches_pyproject_dependencies_and_dev_group() -> None:
    """CI-06: local (pyproject/uv.lock) and CI (requirements.txt) resolve one set."""
    py = _pyproject()
    declared = {_norm(r) for r in py["project"]["dependencies"]}
    declared |= {_norm(r) for r in py["dependency-groups"]["dev"]}
    assert declared == _requirements_txt_set()


def test_requirements_txt_has_no_includes_of_local_only_files() -> None:
    """CI-06: torch/face requirement files must never leak into the CI install."""
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert not re.search(r"^\s*-r\b", text, re.MULTILINE)
    assert "torch" not in _requirements_txt_set()


@pytest.mark.parametrize("path", ["tools/ci.sh", ".github/workflows/ci.yml"])
def test_ci_entry_points_never_install_local_only_requirements(path: str) -> None:
    """CI-06: requirements-parser.txt / requirements-face.txt are never installed in CI."""
    text = (ROOT / path).read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "requirements-parser" not in code
    assert "requirements-face" not in code


def test_ci_script_is_strict_and_runs_every_gate_stage() -> None:
    """CI-11: set -euo pipefail, and ruff check, ruff format --check, mypy, pytest all run."""
    text = (ROOT / "tools" / "ci.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert '"$BIN/ruff" check .' in text
    assert '"$BIN/ruff" format --check .' in text
    assert '"$BIN/mypy"' in text
    assert '-m "not slow" --strict-markers -W error::RuntimeWarning' in text
    assert "| tee" not in text


def test_ci_workflow_runs_the_same_script_on_python_3_14() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "tools/ci.sh" in text
    assert '"3.14"' in text


def test_python_version_is_3_14_everywhere() -> None:
    """CI-07: interpreter, pyproject, .python-version and uv.lock agree."""
    assert sys.version_info[:2] == (3, 14)
    assert _pyproject()["project"]["requires-python"] == ">=3.14,<3.15"
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.14"
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    match = re.search(r'^requires-python = "([^"]+)"', lock, re.MULTILINE)
    assert match is not None
    # uv normalises ">=3.14,<3.15" to "==3.14.*"
    spec = match.group(1)
    assert spec == "==3.14.*" or (">=3.14" in spec and "<3.15" in spec)


def test_models_module_imports_under_pep_649() -> None:
    """CI-07: agent/models.py relies on deferred annotations (3.14 floor)."""
    import agent.models  # noqa: F401


def test_pytest_config_enforces_strict_markers_and_runtime_warnings() -> None:
    """CI-02 / CI-05."""
    opts = _pyproject()["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in opts["addopts"]
    assert "error::RuntimeWarning" in opts["filterwarnings"]


def test_ruff_config_selects_the_honesty_rules_and_excludes_only_scratch_dirs() -> None:
    """CI-03: T20/PGH/BLE/S110/ASYNC/PT are on; T20 is waived for CLI scripts only."""
    ruff = _pyproject()["tool"]["ruff"]
    selected = set(ruff["lint"]["select"])
    assert {"T20", "PGH", "BLE", "S110", "ASYNC", "PT"} <= selected
    assert set(ruff["extend-exclude"]) == {"scratch", "archive", "experiments", "capybara_3d"}
    for pattern, rules in ruff["lint"]["per-file-ignores"].items():
        assert not pattern.startswith("agent"), f"{pattern} must not waive rules in agent/"
        assert "T20" in rules or pattern.startswith("tests")


def test_mypy_config_has_no_global_ignore_missing_imports() -> None:
    """CI-04: stub gaps are handled per module, never globally."""
    mypy = _pyproject()["tool"]["mypy"]
    assert "ignore_missing_imports" not in mypy
    assert mypy["strict"] is True
    assert "agent" in mypy["files"]


@pytest.mark.parametrize("path", ["tools/ci_clean.sh", ".github/workflows/ci.yml"])
def test_ci_installs_from_the_lock_not_from_unpinned_requirements(path: str) -> None:
    """M1: CI and ci_clean.sh use `uv sync --locked`, so tool versions cannot drift."""
    text = (ROOT / path).read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "uv sync --locked" in code
    assert "-r requirements.txt" not in code


def test_uv_lock_is_in_sync_with_pyproject() -> None:
    """M1: `uv lock --check` passes, so `uv sync --locked` cannot fail in CI."""
    import shutil
    import subprocess

    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("uv is required to verify uv.lock")
    proc = subprocess.run(
        [uv, "lock", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
