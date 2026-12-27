#!/usr/bin/env bash
# Iron Gate: the single entry point for local runs and CI (same script, both places).
# Fails on the first failing stage; set -e + pipefail means no stage can be
# masked by a pipe (CI-11). Uses the repo .venv tools so versions match CI.
set -euo pipefail

cd "$(dirname "$0")/.."
BIN=".venv/bin"

"$BIN/ruff" check .
"$BIN/ruff" format --check .
"$BIN/mypy"
"$BIN/pytest" -m "not slow" --strict-markers -W error::RuntimeWarning \
    -W error::pytest.PytestUnraisableExceptionWarning \
    -W error::pytest.PytestUnhandledThreadExceptionWarning
