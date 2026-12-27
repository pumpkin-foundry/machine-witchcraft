"""Skip/xfail policy hooks (CI-01), registered by tests/conftest.py as a plugin.

Kept in its own module so the nested-pytest meta-tests can copy exactly this
file (plus skip_policy.py) into a sandbox.
"""

import os

import pytest

from tests.skip_policy import (
    ALLOWED_SKIPS_FILE,
    REQUIRE_SLOW_ENV,
    find_unexpected_skips,
    parse_allowed_skips,
)

# Node ids of every skip, xfail and strict-XPASS seen this session. A skip at
# collection time (module-level pytest.skip / pytest.importorskip) arrives as a
# CollectReport, not a TestReport, so both hooks feed the same list.
_skipped_node_ids: list[str] = []


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """Record module-level skips (pytest.skip(allow_module_level=True), importorskip)."""
    if report.skipped:
        _skipped_node_ids.append(report.nodeid)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Record skips, xfails and strict XPASSes; all must be allowlisted (CI-01)."""
    if report.when not in ("setup", "call"):
        return
    if report.skipped:  # includes xfailed (wasxfail set): an xfail hides a failing test
        _skipped_node_ids.append(report.nodeid)
    elif report.failed and "[XPASS(strict)]" in str(report.longrepr):
        _skipped_node_ids.append(report.nodeid)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the run on any skip/xfail not in tests/allowed_skips.txt (CI-01)."""
    allowed = parse_allowed_skips(ALLOWED_SKIPS_FILE.read_text(encoding="utf-8"))
    bad = find_unexpected_skips(
        _skipped_node_ids, allowed, require_slow=os.environ.get(REQUIRE_SLOW_ENV) == "1"
    )
    if bad:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                "UNEXPECTED SKIPS (skip/xfail/xpass not in tests/allowed_skips.txt):", red=True
            )
            for node_id in bad:
                reporter.write_line(f"  {node_id}", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
