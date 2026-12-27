"""Tests for agent/field_coverage.py -- the coarse, best-effort field-drop
heuristic (word-stem overlap between a job-config field and the final
prompt text)."""

from agent.field_coverage import (
    FIELD_COVERAGE_THRESHOLD,
    content_word_stems,
    field_coverage_ratio,
    find_uncovered_fields,
)


def test_content_word_stems_drops_stopwords() -> None:
    stems = content_word_stems("she is wearing a traditional saree")
    assert "she" not in stems
    assert "is" not in stems
    assert "a" not in stems
    assert "wear" in stems or "wearing" in stems
    assert "traditional" in stems
    assert "saree" in stems


def test_content_word_stems_drops_short_words() -> None:
    # Nothing under _MIN_CONTENT_WORD_LEN (3) chars survives, even a
    # non-stopword like "owl" (3 chars is the boundary, "ox"/"by" at 2
    # chars must be dropped).
    stems = content_word_stems("an ox owl seen by us")
    assert "ox" not in stems
    assert all(len(stem) >= 3 for stem in stems)


def test_content_word_stems_is_case_insensitive() -> None:
    assert content_word_stems("TRADITIONAL SAREE") == content_word_stems("traditional saree")


def test_content_word_stems_normalizes_plural_via_suffix_stripping() -> None:
    singular = content_word_stems("a golden bangle")
    plural = content_word_stems("golden bangles")
    assert "bangle" in singular or singular & plural
    assert singular & plural  # some stem must be shared between singular/plural


def test_content_word_stems_guards_double_s_words() -> None:
    # "dress" must not be truncated to a 1-2 char fragment by a naive "s"
    # strip -- and "dress"/"dresses" must still share a stem.
    dress = content_word_stems("a red dress")
    dresses = content_word_stems("red dresses")
    assert dress & dresses
    for stem in dress:
        assert len(stem) >= 3


def test_field_coverage_ratio_full_overlap() -> None:
    ratio = field_coverage_ratio(
        "traditional saree", "she wears a traditional saree with gold trim"
    )
    assert ratio == 1.0


def test_field_coverage_ratio_zero_overlap() -> None:
    ratio = field_coverage_ratio(
        "traditional embroidered saree", "she stands nude in an empty white room"
    )
    assert ratio == 0.0


def test_field_coverage_ratio_partial_overlap() -> None:
    ratio = field_coverage_ratio(
        "traditional embroidered saree with gold thread",
        "she wears a saree, nothing else mentioned",
    )
    assert ratio is not None
    assert 0.0 < ratio < 1.0


def test_field_coverage_ratio_none_for_content_free_field() -> None:
    assert field_coverage_ratio("in the", "anything at all here") is None


def test_field_coverage_ratio_none_for_empty_field() -> None:
    assert field_coverage_ratio("", "anything at all here") is None


def test_find_uncovered_fields_flags_dropped_field() -> None:
    fields = {"outfit": "traditional embroidered saree", "mood": "somber candlelight"}
    prompt = "she sits quietly, somber candlelight flickering across her face"
    flagged = find_uncovered_fields(fields, prompt)
    flagged_names = {name for name, _, _ in flagged}
    assert flagged_names == {"outfit"}


def test_find_uncovered_fields_flags_nothing_when_all_covered() -> None:
    fields = {"outfit": "traditional saree", "mood": "somber candlelight"}
    prompt = "wrapped in a traditional saree, she sits in somber candlelight"
    assert find_uncovered_fields(fields, prompt) == []


def test_find_uncovered_fields_respects_custom_threshold() -> None:
    fields = {"outfit": "traditional embroidered golden saree with red trim"}
    # Only "saree" survives -- roughly 1/5 content words, right around
    # FIELD_COVERAGE_THRESHOLD.
    prompt = "she wears a beautiful saree"
    flagged_default = find_uncovered_fields(fields, prompt, threshold=FIELD_COVERAGE_THRESHOLD)
    flagged_strict = find_uncovered_fields(fields, prompt, threshold=0.9)
    assert flagged_strict != []  # a near-1.0 threshold flags almost everything
    assert len(flagged_strict) >= len(flagged_default)


def test_find_uncovered_fields_ignores_content_free_field() -> None:
    fields = {"outfit": "in the", "mood": "somber candlelight"}
    prompt = "completely unrelated text about a spaceship"
    flagged_names = {name for name, _, _ in find_uncovered_fields(fields, prompt)}
    assert "outfit" not in flagged_names
    assert "mood" in flagged_names
