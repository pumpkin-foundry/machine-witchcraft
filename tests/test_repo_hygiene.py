"""Tracked-file hygiene (M5): no real RunPod pod ids in proxy hostnames, no secret shapes.

Scans the files git tracks (or, in a `git archive` export with no .git, every
file under the repo root except virtualenvs and caches).
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent

# A real pod id is 10+ lowercase alphanumerics; placeholders such as <POD_ID>
# or <pod-id> contain angle brackets and never match.
_POD_PROXY_RE = re.compile(r"\b[a-z0-9]{10,}-\d{2,5}\.proxy\.runpod\.net\b")
_SECRET_RES = {
    "runpod api key": re.compile(r"\brpa_[A-Za-z0-9]{16,}"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "api secret key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "aws access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}
_SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".mypy_cache", ".ruff_cache"}
_SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".safetensors", ".pt", ".tgz", ".lock"}


def tracked_files() -> list[Path]:
    """Files under version control; falls back to a directory walk without .git."""
    if (ROOT / ".git").exists():
        out = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        paths = [ROOT / name for name in out.split("\0") if name]
    else:
        paths = [
            p
            for p in ROOT.rglob("*")
            if p.is_file() and not (set(p.relative_to(ROOT).parts) & _SKIP_DIRS)
        ]
    return [p for p in paths if p.is_file() and p.suffix.lower() not in _SKIP_SUFFIXES]


def scan_text(text: str) -> list[str]:
    """Return the hygiene problems found in ``text`` (empty when clean)."""
    problems = [f"pod proxy hostname: {m.group(0)}" for m in _POD_PROXY_RE.finditer(text)]
    for label, rx in _SECRET_RES.items():
        problems += [f"{label} shape" for _ in rx.finditer(text)]
    return problems


def test_scan_text_flags_real_pod_proxy_hostname() -> None:
    # Built by concatenation so this file does not itself contain a pod hostname.
    host = "rxcpuzvn5s7a2i" + "-8188.proxy.runpod.net"
    assert scan_text(f"curl https://{host}/x") == [f"pod proxy hostname: {host}"]


def test_scan_text_allows_placeholder_pod_ids() -> None:
    assert (
        scan_text("https://<POD_ID>-8188.proxy.runpod.net and <pod-id>-8188.proxy.runpod.net") == []
    )


def test_scan_text_flags_secret_shaped_strings() -> None:
    fakes = [
        "rpa_" + "A" * 24,
        "ghp_" + "b" * 36,
        "sk-" + "c" * 30,
        "AKIA" + "D" * 16,
    ]
    for fake in fakes:
        assert scan_text(f"key = {fake}"), fake


def test_tracked_files_contain_no_pod_hostnames_or_secret_shapes() -> None:
    offenders: dict[str, list[str]] = {}
    for path in tracked_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        problems = scan_text(text)
        if problems:
            offenders[str(path.relative_to(ROOT))] = problems
    assert offenders == {}
