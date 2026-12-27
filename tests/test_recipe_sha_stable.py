"""H4-D: recipe_sha256 must not depend on the process's string-hash seed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from agent.recipe import RenderRecipe, recipe_sha256

REPO = Path(__file__).resolve().parent.parent
PARITY = REPO / "recipes" / "_parity_hero5.json"
SNIPPET = (
    "from pathlib import Path\n"
    "from agent.recipe import RenderRecipe, recipe_sha256\n"
    f"r = RenderRecipe.model_validate_json(Path({str(PARITY)!r}).read_text(encoding='utf-8'))\n"
    "print(recipe_sha256(r))\n"
)


def _sha_under_seed(seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", SNIPPET],
        env=env,
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def test_recipe_sha256_is_identical_across_python_hash_seeds() -> None:
    recipe = RenderRecipe.model_validate_json(PARITY.read_text(encoding="utf-8"))
    assert len(recipe.overrides) >= 2  # the case that used to be order-dependent
    shas = {_sha_under_seed(seed) for seed in ("1", "2", "3", "4", "5", "6")}
    assert len(shas) == 1
    assert shas == {recipe_sha256(recipe)}


def test_recipe_sha256_serialises_overrides_sorted() -> None:
    recipe = RenderRecipe.model_validate_json(PARITY.read_text(encoding="utf-8"))
    assert recipe.model_dump(mode="json")["overrides"] == sorted(recipe.overrides)
