"""Tests for agent/characters.py -- the per-character JSON config registry."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from agent.characters import (
    CharacterNotFoundError,
    available_character_ids,
    character_lora_spec,
    deep_merge,
    load_character,
)

CHARACTERS_DIR = Path(__file__).parent.parent / "characters"


def test_character_lora_spec_persona_1_returns_identity_lora() -> None:
    """persona_1 (use_lora=True) resolves to a LoraSpec matching its config."""
    profile = load_character("persona_1")
    spec = character_lora_spec(profile)
    assert spec is not None
    assert spec.comfy_name == "saree_lora.safetensors"
    assert spec.lora_strength == 1.0


def test_character_lora_spec_capybara_returns_none() -> None:
    """capybara (use_lora=False) has no identity LoRA."""
    profile = load_character("capybara")
    assert character_lora_spec(profile) is None


# --- local overlay -----------------------------------------------------------


def _base_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "character_id": "tester",
        "core_identity": "neutral identity",
        "seed_bank": [1, 2],
        "lora_strength": 0.5,
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }
    cfg.update(overrides)
    return cfg


def _write(directory: Path, name: str, data: Any) -> None:
    (directory / name).write_text(json.dumps(data), encoding="utf-8")


def test_load_character_without_overlay_uses_tracked_file_only(tmp_path: Path) -> None:
    _write(tmp_path, "tester.json", _base_config())

    profile = load_character("tester", characters_dir=tmp_path)

    assert profile.core_identity == "neutral identity"
    assert profile.physical_descriptors == {}


def test_load_character_with_overlay_overlay_wins_and_dicts_merge(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "tester.json",
        _base_config(physical_descriptors={"hair": "dark", "build": "base"}),
    )
    _write(
        tmp_path,
        "tester.local.json",
        {
            "core_identity": "overlay identity",
            "physical_descriptors": {"build": "overlay", "extra": "added"},
            "seed_bank": [9],
        },
    )

    profile = load_character("tester", characters_dir=tmp_path)

    assert profile.core_identity == "overlay identity"
    assert profile.physical_descriptors == {"hair": "dark", "build": "overlay", "extra": "added"}
    assert profile.seed_bank == [9]  # lists are replaced, not concatenated
    assert profile.lora_strength == 0.5  # untouched tracked value survives


def test_load_character_overlay_does_not_alter_tracked_file(tmp_path: Path) -> None:
    _write(tmp_path, "tester.json", _base_config())
    before = (tmp_path / "tester.json").read_text(encoding="utf-8")
    _write(tmp_path, "tester.local.json", {"core_identity": "x"})

    load_character("tester", characters_dir=tmp_path)

    assert (tmp_path / "tester.json").read_text(encoding="utf-8") == before


def test_load_character_overlay_without_tracked_file_raises_not_found(tmp_path: Path) -> None:
    _write(tmp_path, "tester.local.json", {"core_identity": "orphan"})

    with pytest.raises(CharacterNotFoundError):
        load_character("tester", characters_dir=tmp_path)


def test_load_character_overlay_that_is_not_an_object_raises_value_error(tmp_path: Path) -> None:
    _write(tmp_path, "tester.json", _base_config())
    _write(tmp_path, "tester.local.json", ["not", "an", "object"])

    with pytest.raises(ValueError, match="tester.local.json"):
        load_character("tester", characters_dir=tmp_path)


def test_load_character_overlay_with_malformed_json_raises_value_error(tmp_path: Path) -> None:
    _write(tmp_path, "tester.json", _base_config())
    (tmp_path / "tester.local.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="tester.local.json"):
        load_character("tester", characters_dir=tmp_path)


def test_load_character_overlay_cannot_change_character_id(tmp_path: Path) -> None:
    _write(tmp_path, "tester.json", _base_config())
    _write(tmp_path, "tester.local.json", {"character_id": "someone_else"})

    with pytest.raises(ValueError, match="declares character_id"):
        load_character("tester", characters_dir=tmp_path)


def test_available_character_ids_excludes_local_overlays(tmp_path: Path) -> None:
    _write(tmp_path, "tester.json", _base_config())
    _write(tmp_path, "tester.local.json", {})
    _write(tmp_path, "other.json", _base_config(character_id="other"))

    assert available_character_ids(tmp_path) == ["other", "tester"]


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1}, "c": [1]}
    overlay = {"a": {"d": 2}, "c": [2]}

    merged = deep_merge(base, overlay)

    assert merged == {"a": {"b": 1, "d": 2}, "c": [2]}
    assert base == {"a": {"b": 1}, "c": [1]}
    assert overlay == {"a": {"d": 2}, "c": [2]}


def test_deep_merge_overlay_scalar_replaces_base_dict() -> None:
    assert deep_merge({"a": {"b": 1}}, {"a": "flat"}) == {"a": "flat"}


# --- tracked files stay free of explicit descriptors -------------------------

# Anatomy words that must never appear in any string of a tracked human
# character file; explicit text belongs in characters/<id>.local.json.
_ANATOMY_RE = re.compile(
    r"areola|nipple|breast|\bbust\b|cleavage|navel|stretch mark|underarm|thigh|"
    r"\bhips?\b|buttock|genital|labia|voluptuous|chubby|seductive|provocative|\bmilf\b",
    re.IGNORECASE,
)
# Skin-detail words that must not appear in a neutralized core_identity.
_SKIN_DETAIL_RE = re.compile(
    r"\bskin\b|\bpores?\b|melasma|\bmoles?\b|freckle|wrinkle|crow's feet", re.IGNORECASE
)


def _string_leaves(value: Any, path: str = "$") -> list[tuple[str, str]]:
    """Every (json-path, string) leaf in a JSON value, walking lists and nested dicts."""
    if isinstance(value, str):
        return [(path, value)]
    if isinstance(value, dict):
        return [leaf for k, v in value.items() for leaf in _string_leaves(v, f"{path}.{k}")]
    if isinstance(value, list):
        return [leaf for i, v in enumerate(value) for leaf in _string_leaves(v, f"{path}[{i}]")]
    return []


def _descriptor_violations(data: dict[str, Any]) -> list[str]:
    """Return the reasons a tracked character dict violates the no-descriptor rule.

    The anatomy regex is applied to EVERY string leaf of the whole JSON
    (lists and nested dicts included), so a descriptor cannot hide in a new
    field, a list element or a nested object.
    """
    problems: list[str] = []
    if data.get("physical_descriptors"):
        problems.append("physical_descriptors must be absent or empty in a tracked file")
    if data.get("character_type", "human") == "human":
        for path, text in _string_leaves(data):
            if _ANATOMY_RE.search(text):
                problems.append(f"{path.removeprefix('$.')}: anatomical text")
        identity = data.get("core_identity", "")
        if isinstance(identity, str) and _SKIN_DETAIL_RE.search(identity):
            problems.append("core_identity: skin-detail text")
    return problems


def test_descriptor_violations_flags_a_bad_fixture(tmp_path: Path) -> None:
    bad = _base_config(
        physical_descriptors={"bust": "x"},
        core_identity="woman with visible pores and a gentle cleavage",
    )
    _write(tmp_path, "bad.json", bad)

    problems = _descriptor_violations(json.loads((tmp_path / "bad.json").read_text("utf-8")))

    assert "physical_descriptors must be absent or empty in a tracked file" in problems
    assert "core_identity: anatomical text" in problems
    assert "core_identity: skin-detail text" in problems


def test_descriptor_violations_passes_a_neutral_fixture() -> None:
    assert _descriptor_violations(_base_config()) == []


def test_tracked_persona_1_has_no_physical_descriptors_key() -> None:
    """Reads the tracked file directly (never through the overlay loader)."""
    data = json.loads((CHARACTERS_DIR / "persona_1.json").read_text(encoding="utf-8"))
    assert "physical_descriptors" not in data


@pytest.mark.parametrize(
    "path",
    sorted(p for p in CHARACTERS_DIR.glob("*.json") if not p.name.endswith(".local.json")),
    ids=lambda p: p.stem,
)
def test_tracked_character_files_contain_no_explicit_descriptors(path: Path) -> None:
    """Every tracked character file, independent of any local overlay."""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert _descriptor_violations(data) == []


def test_tracked_persona_1_style_register_has_no_skin_detail_text() -> None:
    data = json.loads((CHARACTERS_DIR / "persona_1.json").read_text(encoding="utf-8"))
    assert not _SKIN_DETAIL_RE.search(data["style_register"])


def test_default_load_character_ignores_the_local_overlay_during_tests() -> None:
    """M3: the autouse fixture isolates tests from characters/*.local.json, so a
    developer's gitignored overlay cannot change results (local == CI)."""
    tracked = json.loads((CHARACTERS_DIR / "persona_1.json").read_text(encoding="utf-8"))

    profile = load_character("persona_1")

    assert profile.core_identity == tracked["core_identity"]
    assert profile.style_register == tracked["style_register"]
    assert profile.physical_descriptors == {}
    assert "persona_1.local" not in available_character_ids()


def test_descriptor_violations_catches_a_descriptor_hidden_in_a_list() -> None:
    data = _base_config(tags=["warm", "full cleavage visible"])

    assert _descriptor_violations(data) == ["tags[1]: anatomical text"]


def test_descriptor_violations_catches_a_descriptor_hidden_in_a_nested_dict() -> None:
    data = _base_config(notes={"outer": {"inner": ["ok", {"deep": "plush thighs"}]}})

    assert _descriptor_violations(data) == ["notes.outer.inner[1].deep: anatomical text"]


def test_descriptor_violations_skips_anatomy_words_for_non_human_characters() -> None:
    data = _base_config(character_type="non_human", core_identity="cream-colored belly")

    assert _descriptor_violations(data) == []


@pytest.mark.parametrize(
    "bad_id",
    ["../secret", "..", "a/b", "a\\b", "Persona_1", "persona-1", "", "persona_1 ", "x.json", "é"],
)
def test_load_character_rejects_ids_that_are_not_lowercase_alnum_underscore(
    tmp_path: Path, bad_id: str
) -> None:
    chars = tmp_path / "characters"
    chars.mkdir()
    _write(tmp_path, "secret.json", _base_config(character_id="../secret"))

    with pytest.raises(ValueError, match="invalid character_id"):
        load_character(bad_id, characters_dir=chars)


def test_load_character_rejection_happens_before_any_filesystem_access(tmp_path: Path) -> None:
    """A traversal id must not even produce CharacterNotFoundError (no path probing)."""
    with pytest.raises(ValueError, match="invalid character_id"):
        load_character("../../etc/passwd", characters_dir=tmp_path / "does_not_exist")


def test_load_character_accepts_digits_and_underscores(tmp_path: Path) -> None:
    _write(tmp_path, "persona_12.json", _base_config(character_id="persona_12"))

    assert load_character("persona_12", characters_dir=tmp_path).character_id == "persona_12"
