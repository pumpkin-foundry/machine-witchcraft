"""Tests for agent/skin_texture_lexicon.py -- the airbrushed/plastic-skin
avoid-list and its positive-emphasis counterpart."""

from agent.skin_texture_lexicon import (
    SKIN_TEXTURE_AVOID_SAMPLE_TERMS,
    SKIN_TEXTURE_AVOID_TERMS,
    SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS,
    SKIN_TEXTURE_EMPHASIS_TERMS,
    build_skin_texture_emphasis_instruction,
    build_skin_texture_instruction,
    find_skin_texture_matches,
)


def test_find_skin_texture_matches_detects_exact_term() -> None:
    text = "she leans against the wall, plastic skin catching the light"
    assert "plastic skin" in find_skin_texture_matches(text)


def test_find_skin_texture_matches_is_case_insensitive() -> None:
    text = "FLAWLESS SKIN under the studio lights"
    assert "flawless skin" in find_skin_texture_matches(text)


def test_find_skin_texture_matches_returns_empty_for_clean_text() -> None:
    text = "visible skin pores and a few subtle blemishes across her cheek"
    assert find_skin_texture_matches(text) == []


def test_find_skin_texture_matches_finds_multiple_distinct_terms() -> None:
    text = "airbrushed and retouched to a glossy skin finish"
    matches = find_skin_texture_matches(text)
    assert set(matches) == {"airbrushed", "retouched", "glossy skin"}


def test_find_skin_texture_matches_rejects_hyphen_adjacent_compound() -> None:
    # "airbrushed" directly adjacent to hyphens on both sides must not match
    # -- mirrors the former prompt_lexicons contains_term hyphen-adjacency
    # exclusion (cinematography/compound-word usage outnumbers genuine
    # avoid-list usage in that shape).
    text = "a well-airbrushed-photo hung on the wall"
    assert "airbrushed" not in find_skin_texture_matches(text)


def test_find_skin_texture_matches_word_boundary_rejects_partial_word() -> None:
    # "poreless" is a substring of "hyporeless" but must not match as a
    # whole word -- word-boundary matching must reject a term embedded
    # inside a longer, unrelated word.
    text = "a hyporeless material used in the prop"
    assert "poreless" not in find_skin_texture_matches(text)


def test_find_skin_texture_matches_multi_word_requires_adjacency() -> None:
    # "smooth skin" must not match when "smooth" and "skin" are not adjacent.
    text = "smooth jazz played while she examined her skin closely"
    assert "smooth skin" not in find_skin_texture_matches(text)


def test_build_skin_texture_instruction_contains_every_sample_term() -> None:
    # The prompt-facing instruction only renders the short representative
    # sample now, not the full 16-term list -- see
    # SKIN_TEXTURE_AVOID_SAMPLE_TERMS's docstring. Enforcement against the
    # FULL list still happens post-generation via find_skin_texture_matches,
    # which this test does not exercise.
    instruction = build_skin_texture_instruction()
    for term in SKIN_TEXTURE_AVOID_SAMPLE_TERMS:
        assert term in instruction


def test_build_skin_texture_instruction_does_not_enumerate_full_avoid_list() -> None:
    # Regression guard: the instruction text must stay short -- if this ever
    # starts failing, someone re-inlined the full 16-term list into the
    # prompt-facing text, defeating the whole point of this shrink.
    #
    # Checked via find_skin_texture_matches (the real word-boundary matcher),
    # not a naive substring check -- a naive `term not in instruction` check
    # false-positives on "retouched" appearing as a substring of "unretouched"
    # in the instruction's own natural-language phrasing, which is not an
    # instance of the term "retouched" itself and not the enumeration bug
    # this test guards against.
    instruction = build_skin_texture_instruction()
    non_sample_terms = set(SKIN_TEXTURE_AVOID_TERMS) - set(SKIN_TEXTURE_AVOID_SAMPLE_TERMS)
    assert non_sample_terms, "sanity check: sample must be a strict subset of the full list"
    matches = find_skin_texture_matches(instruction)
    for term in non_sample_terms:
        assert term not in matches


def test_build_skin_texture_instruction_states_general_principle() -> None:
    # The shortened instruction must still cover everything not named
    # explicitly via a general principle, not just the sample terms.
    instruction = build_skin_texture_instruction().lower()
    assert "flawlessly perfected" in instruction or "synthetic" in instruction


def test_build_skin_texture_instruction_prefers_natural_texture_language() -> None:
    instruction = build_skin_texture_instruction()
    assert "pores" in instruction.lower()
    assert "natural" in instruction.lower()


def test_skin_texture_emphasis_terms_has_no_duplicates() -> None:
    assert len(SKIN_TEXTURE_EMPHASIS_TERMS) == len(set(SKIN_TEXTURE_EMPHASIS_TERMS))


def test_skin_texture_emphasis_terms_disjoint_from_avoid_terms() -> None:
    # These two lists describe opposite framings of the same domain -- a
    # term accidentally present in both would mean the instructions
    # contradict each other.
    assert set(SKIN_TEXTURE_EMPHASIS_TERMS).isdisjoint(SKIN_TEXTURE_AVOID_TERMS)


def test_build_skin_texture_emphasis_instruction_contains_every_sample_term() -> None:
    # Same shrink as the avoid-list instruction: only the short
    # representative sample is rendered, not the full 14-term list -- see
    # SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS's docstring.
    instruction = build_skin_texture_emphasis_instruction()
    for term in SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS:
        assert term in instruction


def test_build_skin_texture_emphasis_instruction_does_not_enumerate_full_list() -> None:
    # Regression guard mirroring the avoid-list's equivalent test.
    instruction = build_skin_texture_emphasis_instruction()
    non_sample_terms = set(SKIN_TEXTURE_EMPHASIS_TERMS) - set(SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS)
    assert non_sample_terms, "sanity check: sample must be a strict subset of the full list"
    for term in non_sample_terms:
        assert term not in instruction


def test_build_skin_texture_emphasis_instruction_is_not_a_strict_checklist() -> None:
    # The task explicitly frames these as "not required every time" --
    # the instruction text must say so, not just list the terms.
    instruction = build_skin_texture_emphasis_instruction().lower()
    assert "not a checklist" in instruction or "inspiration" in instruction
