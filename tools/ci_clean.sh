#!/usr/bin/env bash
# Reproduce CI locally: export the COMMITTED tree (git archive HEAD, so no
# untracked/ignored files such as local overlays or configs), build a fresh
# Python 3.14 venv from the committed uv.lock (runtime deps + the dev group;
# no torch/transformers/insightface: requirements-parser.txt and
# requirements-face.txt are never installed), then run tools/ci.sh there.
# Installing from the lock, not from unpinned ranges, means a new ruff/mypy
# minor cannot make CI diverge from local. Exits non-zero if any stage fails.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
command -v uv >/dev/null || { echo "ci_clean: uv is required" >&2; exit 2; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/mw-ci-clean.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

git -C "$REPO" archive HEAD | tar -x -C "$TMP"
cd "$TMP"
uv sync --locked --python 3.14
tools/ci.sh
echo "ci_clean: OK (commit $(git -C "$REPO" rev-parse --short HEAD))"
