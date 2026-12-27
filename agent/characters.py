"""Per-character JSON config registry.

Loads CharacterProfile instances from JSON files under ``characters/`` so
character-specific values (identity, LoRA, style register) never get
hardcoded into orchestration code (agent/image.py,
generate_from_json.py). Each character owns exactly one tracked file:
``characters/<character_id>.json``.

Local overlay: if ``characters/<character_id>.local.json`` exists it is
deep-merged OVER the tracked file (overlay wins). The overlay is gitignored
(``characters/*.local.json``) and is where explicit physical descriptors and
the full-detail identity text live, so they never enter version control.
Dicts merge key by key; every other value (lists included) is replaced
wholesale by the overlay's value.
"""

import json
import re
from pathlib import Path
from typing import Any

from agent.models import CharacterProfile, LoraSpec

CHARACTERS_DIR: Path = Path(__file__).parent.parent / "characters"
LOCAL_OVERLAY_SUFFIX: str = ".local.json"
_CHARACTER_ID_RE = re.compile(r"[a-z0-9_]+")


class CharacterNotFoundError(Exception):
    """Raised when no JSON config exists for a requested character_id."""


def available_character_ids(characters_dir: Path | None = None) -> list[str]:
    """List all character ids with a config file present.

    Args:
        characters_dir: Directory to scan for ``<character_id>.json`` files.
            Defaults to ``CHARACTERS_DIR``, looked up at call time so tests can
            redirect it.

    Returns:
        Sorted list of character ids (JSON file stems). Empty list if the
        directory does not exist -- this is not an error condition, since
        the directory may simply not have been created yet.
    """
    characters_dir = CHARACTERS_DIR if characters_dir is None else characters_dir
    if not characters_dir.is_dir():
        return []
    return sorted(
        path.stem
        for path in characters_dir.glob("*.json")
        if not path.name.endswith(LOCAL_OVERLAY_SUFFIX)
    )


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` over ``base`` without mutating either.

    Args:
        base: The tracked configuration.
        overlay: Local values that win on conflict.

    Returns:
        A new dict. Where both sides hold a dict the merge recurses; in every
        other case (scalars, lists, type mismatch) the overlay value replaces
        the base value.
    """
    merged: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _read_overlay(overlay_path: Path) -> dict[str, Any]:
    """Read and validate a local overlay file.

    Raises:
        ValueError: If the file is not valid JSON or not a JSON object; the
            message names the overlay path so the bad file is obvious.
    """
    try:
        overlay = json.loads(overlay_path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"local overlay {overlay_path} is not valid JSON: {e}") from e
    if not isinstance(overlay, dict):
        raise ValueError(f"local overlay {overlay_path} must be a JSON object")
    return overlay


def load_character(character_id: str, characters_dir: Path | None = None) -> CharacterProfile:
    """Load and validate a character's config from its JSON file.

    If ``<character_id>.local.json`` exists beside the tracked file it is
    deep-merged over it first (see the module docstring).

    Args:
        character_id: Unique character identifier; must match the
            ``character_id`` field inside the loaded JSON file.
        characters_dir: Directory containing ``<character_id>.json``.
            Defaults to the project's ``characters/`` directory.

    Returns:
        Validated CharacterProfile for the requested character.

    Raises:
        ValueError: If ``character_id`` is not lowercase letters, digits and
            underscores only (rejects path traversal such as ``../x``); this
            is checked before any filesystem access.
        CharacterNotFoundError: If no JSON file exists for character_id.
        ValueError: If the file's ``character_id`` field does not match
            the requested character_id, or if the JSON is malformed / fails
            CharacterProfile validation (the underlying error is wrapped
            only to prepend the file path -- it is never swallowed).
    """
    if not _CHARACTER_ID_RE.fullmatch(character_id):
        raise ValueError(
            f"invalid character_id {character_id!r}: use lowercase letters, digits and underscores"
        )
    characters_dir = CHARACTERS_DIR if characters_dir is None else characters_dir
    path = characters_dir / f"{character_id}.json"
    if not path.exists():
        raise CharacterNotFoundError(
            f"No character config at {path}. "
            f"Available characters: {available_character_ids(characters_dir)}"
        )

    overlay_path = characters_dir / f"{character_id}{LOCAL_OVERLAY_SUFFIX}"
    try:
        raw = json.loads(path.read_text())
        if overlay_path.exists():
            overlay = _read_overlay(overlay_path)
            raw = deep_merge(raw, overlay)
        profile = CharacterProfile.model_validate(raw)
    except Exception as e:
        raise ValueError(f"Failed to load character config at {path}: {e}") from e

    if profile.character_id != character_id:
        raise ValueError(
            f"Character config at {path} declares character_id "
            f"{profile.character_id!r}, but was requested as {character_id!r}"
        )

    return profile


def comfy_lora_name(profile: CharacterProfile) -> str | None:
    """Resolve the ComfyUI LoRA checkpoint filename for a character, if any.

    Args:
        profile: Character to resolve a LoRA filename for.

    Returns:
        The LoRA checkpoint filename (basename only, as ComfyUI expects),
        or None if the character has ``use_lora=False``.

    Raises:
        ValueError: If ``use_lora`` is True but neither ``remote_lora_path``
            nor ``lora_path`` is set on the profile.
    """
    if not profile.use_lora:
        return None
    if profile.remote_lora_path:
        return Path(profile.remote_lora_path).name
    if profile.lora_path:
        return profile.lora_path.name
    raise ValueError(
        f"character {profile.character_id!r} has use_lora=True but no lora_path or remote_lora_path"
    )


def character_lora_spec(profile: CharacterProfile) -> LoraSpec | None:
    """Build the character's own identity LoRA as a LoraSpec, if it has one.

    Args:
        profile: Character to resolve an identity LoraSpec for.

    Returns:
        A LoraSpec for the character's identity LoRA, or None when
        ``profile.use_lora`` is False.

    Raises:
        ValueError: If ``use_lora`` is True but neither ``remote_lora_path``
            nor ``lora_path`` is set on the profile (propagated unchanged
            from comfy_lora_name()).
    """
    if not profile.use_lora:
        return None
    return LoraSpec(lora_name=comfy_lora_name(profile), lora_strength=profile.lora_strength)
