"""Shared test helpers: recipes whose PuLID reference is a real (neutral) fixture file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.recipe import RenderRecipe

DUMMY_REFERENCE = Path(__file__).resolve().parent / "fixtures" / "pulid_ref_dummy.png"


def _repoint(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: (str(DUMMY_REFERENCE) if k == "reference_image" else _repoint(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_repoint(v) for v in obj]
    return obj


def with_dummy_reference(recipe: RenderRecipe) -> RenderRecipe:
    """Copy of ``recipe`` with every PuLID ``reference_image`` pointing at the fixture PNG."""
    return RenderRecipe.model_validate(_repoint(recipe.model_dump(mode="json")))


def seed_run_json(output_root: Path, run_id: str, recipe: RenderRecipe) -> None:
    """Write the run.json an interrupted earlier process would have left (needed to --resume)."""
    import json

    from agent.recipe import recipe_sha256

    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "recipe_name": recipe.recipe_name,
                "recipe_sha256": recipe_sha256(recipe),
                "character_id": recipe.character_id,
                "wardrobe_mode": recipe.wardrobe_mode,
                "overrides": sorted(recipe.overrides),
                "created_at": "2026-12-14T10:00:00Z",
                "status": "failed",
            }
        ),
        encoding="utf-8",
    )
