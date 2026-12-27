"""Skip allowlist policy (CI-01): a skipped test is a silent hole in the gate.

Pure helpers used by ``tests/conftest.py``. Kept separate so they can be unit
tested without driving a nested pytest session.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

ALLOWED_SKIPS_FILE = Path(__file__).parent / "allowed_skips.txt"
REQUIRE_SLOW_ENV = "MW_REQUIRE_SLOW"


def parse_allowed_skips(text: str) -> dict[str, str]:
    """Parse allowlist text into ``{node_id: reason}``.

    Blank lines and lines starting with ``#`` are ignored. A trailing
    ``# reason`` is mandatory.

    Raises:
        ValueError: If an entry has no reason.
    """
    allowed: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        node_id, sep, reason = line.partition("#")
        node_id = node_id.strip()
        reason = reason.strip()
        if not sep or not reason:
            raise ValueError(f"allowed_skips entry has no reason: {raw!r}")
        allowed[node_id] = reason
    return allowed


def find_unexpected_skips(
    skipped_node_ids: Iterable[str], allowed: dict[str, str], require_slow: bool
) -> list[str]:
    """Return the skipped node ids that must fail the run, sorted and de-duplicated.

    Args:
        skipped_node_ids: Node ids of every test that was skipped.
        allowed: Allowlist from :func:`parse_allowed_skips`.
        require_slow: When True the allowlist is ignored and every skip fails.
    """
    if require_slow:
        return sorted(set(skipped_node_ids))
    return sorted({n for n in skipped_node_ids if n not in allowed})
