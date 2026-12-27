"""Dump all module-defined names of a Python module (for shim parity tests).

Usage:
    .venv/bin/python tools/list_module_names.py agent.workflow_graph \
        > tests/fixtures/workflow_graph_names.txt
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
from pathlib import Path


def list_defined_names(module_name: str) -> list[str]:
    """Return sorted top-level names defined (not merely imported) in *module_name*."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    mod = importlib.import_module(module_name)
    source_file = inspect.getsourcefile(mod)
    if source_file is None:
        raise RuntimeError(f"cannot locate source file for {module_name!r}")

    tree = ast.parse(Path(source_file).read_text(encoding="utf-8"), filename=source_file)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return sorted(n for n in names if not (n.startswith("__") and n.endswith("__")))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"Usage: {argv[0]} <dotted.module.name>", file=sys.stderr)
        return 2
    for name in list_defined_names(argv[1]):
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
