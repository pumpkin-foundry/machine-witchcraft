"""Compatibility-shim tests for the Inc 7a agent/graph/ split (spec 4.1, GR-19)."""

from __future__ import annotations

import ast
from pathlib import Path

import agent.graph as graph_pkg
import agent.workflow_graph as wg

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "workflow_graph_names.txt"
SHIM_PATH = Path(__file__).resolve().parent.parent / "agent" / "workflow_graph.py"


def _expected_names() -> list[str]:
    return [
        line.strip()
        for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_every_pre_split_name_reexported_and_identical() -> None:
    """Every name from the pre-split module is importable and identical to agent.graph."""
    names = _expected_names()
    assert names, "workflow_graph_names.txt fixture must be non-empty"

    for name in names:
        assert hasattr(wg, name), f"{name!r} missing from agent.workflow_graph"
        assert hasattr(graph_pkg, name), f"{name!r} missing from agent.graph"
        assert getattr(wg, name) is getattr(graph_pkg, name), (
            f"agent.workflow_graph.{name} is not the same object as agent.graph.{name}"
        )


def test_shim_all_matches_fixture_names() -> None:
    """__all__ on the shim covers every pre-split name (including private helpers)."""
    assert sorted(wg.__all__) == sorted(_expected_names())


def test_shim_uses_explicit_imports_not_star() -> None:
    """Section 4.1: shim must use explicit re-exports, never 'import *'."""
    tree = ast.parse(SHIM_PATH.read_text(encoding="utf-8"), filename=str(SHIM_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name != "*", (
                    f"star import found in {SHIM_PATH}: from {node.module} import *"
                )


def test_upscale_from_json_private_import_works() -> None:
    """GR-19: _hires_target import from agent.workflow_graph works as in upscale_from_json.py."""
    from agent.graph.hires import _hires_target as pkg_hires_target
    from agent.workflow_graph import _hires_target as shim_hires_target

    assert shim_hires_target is pkg_hires_target
    assert shim_hires_target(768, 1152, 1.5) == (1152, 1728)
