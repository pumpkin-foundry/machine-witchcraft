"""M2-E: trigger words are a PREFIX check, not 'appears anywhere'."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from agent.recipe import (
    DEFAULT_LORA_CATALOG_PATH,
    RenderRecipe,
    StageSpec,
    apply_trigger_words,
    load_lora_catalog,
)

PARITY = Path(__file__).resolve().parent / "fixtures" / "parity"
RECIPES = Path(__file__).resolve().parent.parent / "recipes"
PLACEHOLDER = "PLACEHOLDER_PROMPT"
CATALOG = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)


def _stage(t5: str) -> StageSpec:
    recipe = RenderRecipe.model_validate_json(
        (RECIPES / "persona1_two_stage_v1.json").read_text(encoding="utf-8")
    )
    return recipe.stages[0].model_copy(update={"t5xxl": t5})


def test_prose_that_merely_mentions_a_trigger_phrase_still_gets_the_prefix() -> None:
    t5, _, prepended, _ = apply_trigger_words(
        _stage("a portrait with skin imperfections visible near the window"), CATALOG
    )
    _, _, neutral, _ = apply_trigger_words(_stage("a portrait near the window"), CATALOG)
    assert prepended == neutral  # 'appears anywhere' dropped the mentioned trigger here
    assert t5.endswith("a portrait with skin imperfections visible near the window")
    assert t5.startswith(", ".join(prepended).split(",")[0])


def test_prepend_is_idempotent_when_the_prompt_already_opens_with_the_block() -> None:
    first, _, prepended, _ = apply_trigger_words(_stage("some prose"), CATALOG)
    assert prepended
    second, _, prepended2, _ = apply_trigger_words(_stage(first), CATALOG)
    assert second == first
    assert prepended2 == []


def test_a_partially_present_prefix_only_adds_the_missing_trigger() -> None:
    full, _, prepended, _ = apply_trigger_words(_stage("some prose"), CATALOG)
    assert len(prepended) >= 2
    first_only = full.replace(prepended[1], "", 1)
    _, _, again, _ = apply_trigger_words(_stage(first_only), CATALOG)
    assert prepended[0] not in again


@pytest.mark.parametrize(
    ("recipe_file", "stages"),
    [
        ("persona1_two_stage_v1.json", {0: "h6_stage1", 1: "h6_stage2"}),
        ("_parity_hero5.json", {0: "h5_stage1", 1: "h5_stage2"}),
    ],
)
def test_built_t5_text_hash_matches_the_recorded_text_hash(
    recipe_file: str, stages: dict[int, str]
) -> None:
    """sha256 of the built t5 text equals sha256 of the recorded text (no prose in the repo:
    the fixtures carry the recorded trigger prefix + a placeholder body)."""
    recipe = RenderRecipe.model_validate_json((RECIPES / recipe_file).read_text(encoding="utf-8"))
    expected = json.loads((PARITY / "recorded_t5_sha256.json").read_text(encoding="utf-8"))
    for idx, name in stages.items():
        stage = recipe.stages[idx].model_copy(update={"t5xxl": PLACEHOLDER})
        built = apply_trigger_words(stage, CATALOG)[0]
        assert hashlib.sha256(built.encode("utf-8")).hexdigest() == expected[name], name
