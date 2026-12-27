import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tests.skip_policy import (
    ALLOWED_SKIPS_FILE,
    find_unexpected_skips,
    parse_allowed_skips,
)


def test_parse_allowed_skips_reads_node_ids_and_reasons() -> None:
    text = "# header\n\ntests/a.py::test_x  # needs asset\n"
    assert parse_allowed_skips(text) == {"tests/a.py::test_x": "needs asset"}


def test_parse_allowed_skips_rejects_entry_without_reason() -> None:
    with pytest.raises(ValueError, match="no reason"):
        parse_allowed_skips("tests/a.py::test_x\n")


def test_parse_allowed_skips_rejects_entry_with_empty_reason() -> None:
    with pytest.raises(ValueError, match="no reason"):
        parse_allowed_skips("tests/a.py::test_x #   \n")


def test_find_unexpected_skips_passes_allowlisted_skip() -> None:
    allowed = {"tests/a.py::test_x": "r"}
    assert find_unexpected_skips(["tests/a.py::test_x"], allowed, require_slow=False) == []


def test_find_unexpected_skips_flags_unlisted_skip() -> None:
    allowed = {"tests/a.py::test_x": "r"}
    got = find_unexpected_skips(["tests/b.py::test_y", "tests/b.py::test_y"], allowed, False)
    assert got == ["tests/b.py::test_y"]


def test_find_unexpected_skips_require_slow_ignores_allowlist() -> None:
    allowed = {"tests/a.py::test_x": "r"}
    assert find_unexpected_skips(["tests/a.py::test_x"], allowed, require_slow=True) == [
        "tests/a.py::test_x"
    ]


def test_find_unexpected_skips_no_skips_is_clean() -> None:
    assert find_unexpected_skips([], {}, require_slow=True) == []


def test_allowed_skips_file_is_parseable_and_every_entry_has_a_reason() -> None:
    allowed = parse_allowed_skips(ALLOWED_SKIPS_FILE.read_text(encoding="utf-8"))
    assert allowed, "allowlist should document the known slow-test skips"


_SKIPPING_TEST = "import pytest\n\n\ndef test_skips() -> None:\n    pytest.skip('nested')\n"
_HOOK_MESSAGE = "UNEXPECTED SKIPS"


def _run_nested_pytest(
    tmp_path: Path, allowlist: str, test_source: str = _SKIPPING_TEST
) -> subprocess.CompletedProcess[str]:
    """Run a nested pytest in a copy of the conftest hook with one test module.

    The sandbox inherits ``xfail_strict`` from the repo's real pytest config.
    """
    pkg = tmp_path / "tests"
    pkg.mkdir()
    here = Path(__file__).parent
    for name in ("__init__.py", "skip_hook_plugin.py", "skip_policy.py"):
        (pkg / name).write_text((here / name).read_text(encoding="utf-8"), encoding="utf-8")
    (pkg / "conftest.py").write_text(
        'pytest_plugins = ["tests.skip_hook_plugin"]\n', encoding="utf-8"
    )
    (pkg / "allowed_skips.txt").write_text(allowlist, encoding="utf-8")
    (pkg / "test_nested.py").write_text(test_source, encoding="utf-8")
    repo_cfg = tomllib.loads((here.parent / "pyproject.toml").read_text(encoding="utf-8"))
    strict = repo_cfg["tool"]["pytest"]["ini_options"].get("xfail_strict", False)
    (tmp_path / "pytest.ini").write_text(
        f"[pytest]\nxfail_strict = {str(strict).lower()}\n", encoding="utf-8"
    )
    env = {k: v for k, v in os.environ.items() if k != "MW_REQUIRE_SLOW"}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _assert_hook_failed(proc: subprocess.CompletedProcess[str]) -> None:
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert _HOOK_MESSAGE in proc.stdout, proc.stdout


def test_conftest_hook_fails_run_on_unlisted_skip(tmp_path: Path) -> None:
    _assert_hook_failed(_run_nested_pytest(tmp_path, ""))


def test_conftest_hook_passes_run_when_skip_is_allowlisted(tmp_path: Path) -> None:
    proc = _run_nested_pytest(tmp_path, "tests/test_nested.py::test_skips  # test fixture\n")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_conftest_hook_fails_run_on_module_level_skip(tmp_path: Path) -> None:
    src = "import pytest\n\npytest.skip('whole module', allow_module_level=True)\n"
    _assert_hook_failed(_run_nested_pytest(tmp_path, "", src))


def test_conftest_hook_fails_run_on_module_level_importorskip(tmp_path: Path) -> None:
    src = "import pytest\n\npytest.importorskip('definitely_not_a_real_module_xyz')\n"
    _assert_hook_failed(_run_nested_pytest(tmp_path, "", src))


def test_conftest_hook_passes_allowlisted_module_level_skip(tmp_path: Path) -> None:
    src = "import pytest\n\npytest.skip('whole module', allow_module_level=True)\n"
    proc = _run_nested_pytest(tmp_path, "tests/test_nested.py  # test fixture\n", src)
    # pytest itself returns 5 (no tests collected) for a module that only skips;
    # the point is that the hook did not turn it into a failure (rc 1).
    assert proc.returncode == 5, proc.stdout + proc.stderr
    assert _HOOK_MESSAGE not in proc.stdout


def test_conftest_hook_fails_run_on_unlisted_xfail(tmp_path: Path) -> None:
    src = "import pytest\n\n\n@pytest.mark.xfail\ndef test_x() -> None:\n    assert False\n"
    _assert_hook_failed(_run_nested_pytest(tmp_path, "", src))


def test_conftest_hook_passes_allowlisted_xfail(tmp_path: Path) -> None:
    src = "import pytest\n\n\n@pytest.mark.xfail\ndef test_x() -> None:\n    assert False\n"
    proc = _run_nested_pytest(tmp_path, "tests/test_nested.py::test_x  # known bug\n", src)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_conftest_hook_fails_run_on_strict_xpass(tmp_path: Path) -> None:
    src = "import pytest\n\n\n@pytest.mark.xfail\ndef test_x() -> None:\n    assert True\n"
    _assert_hook_failed(_run_nested_pytest(tmp_path, "", src))


def test_repo_config_sets_xfail_strict() -> None:
    cfg = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text("utf-8"))
    assert cfg["tool"]["pytest"]["ini_options"]["xfail_strict"] is True
