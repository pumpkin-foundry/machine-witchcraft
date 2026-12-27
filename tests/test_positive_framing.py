"""Tests for agent/positive_framing.py -- the general prefer-affirmative-
over-negated-phrasing instruction."""

from agent.positive_framing import build_positive_framing_instruction


def test_build_positive_framing_instruction_gives_a_concrete_example_pair() -> None:
    instruction = build_positive_framing_instruction()
    assert "topless" in instruction
    assert "no clothing" in instruction


def test_build_positive_framing_instruction_covers_a_non_skin_example() -> None:
    # This principle is general, not skin-specific -- confirm the text
    # itself reflects that rather than only ever citing skin/clothing.
    instruction = build_positive_framing_instruction()
    assert "clean shaven" in instruction
    assert "no stubble" in instruction


def test_build_positive_framing_instruction_allows_negation_as_secondary_only() -> None:
    # Per the research finding: negation isn't banned outright, only
    # demoted to secondary reinforcement after a positive assertion.
    instruction = build_positive_framing_instruction().lower()
    assert "secondary" in instruction


def test_build_positive_framing_instruction_is_a_single_short_paragraph() -> None:
    # Matches the project's established "concise, light-touch instruction"
    # convention for this model family, not a bulleted prohibition list --
    # i.e. no newlines (so no itemized/bulleted structure), regardless of
    # ordinary em-dash punctuation within the prose.
    instruction = build_positive_framing_instruction()
    assert "\n" not in instruction
