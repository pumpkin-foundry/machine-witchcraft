"""Tests for agent/meta_commentary_lexicon.py -- detecting and stripping
conversational wrapper text (preamble and/or trailing meta-commentary)
around Rocinante's descriptive-prose replies."""

from agent.meta_commentary_lexicon import strip_meta_commentary

REAL_PROSE = (
    "She stands beneath the warm glow of a single overhead lamp, her posture "
    "relaxed and unhurried. The traditional saree drapes in soft, heavy folds "
    "across her shoulders, its embroidered border catching flecks of light "
    "with every small movement. Natural skin pores and faint, realistic "
    "imperfections mark her arms and collarbone, a texture that reads as "
    "authentically human rather than airbrushed or synthetic. Freckles "
    "scatter lightly across her cheeks, and a few subtle stretch marks trace "
    "along her hip, unretouched and matter-of-fact. The room around her is "
    "dim and quiet, lit only by that single warm source, giving the whole "
    "scene a hushed, intimate mood that lingers in the still evening air."
)


def test_strip_meta_commentary_no_change_on_plain_prose() -> None:
    """A plain multi-paragraph descriptive block with no first-person
    meta-commentary about the writing task itself must not be flagged --
    the 'Good' calibration example from the task."""
    result = strip_meta_commentary(REAL_PROSE)
    assert not result.changed
    assert result.stripped_text == REAL_PROSE
    assert result.removed_preamble_paragraphs == []
    assert result.removed_trailing_paragraph is None


def test_strip_meta_commentary_strips_leading_preamble_sentence() -> None:
    """A short colon-terminated preamble sentence naming the edit ('I
    understand -- here's a revised version:') must be detected and
    stripped, leaving the real prose intact."""
    text = "I understand -- here's a revised version:\n\n" + REAL_PROSE
    result = strip_meta_commentary(text)
    assert result.changed
    assert result.stripped_text == REAL_PROSE
    assert result.removed_preamble_paragraphs == ["I understand -- here's a revised version:"]
    assert result.removed_trailing_paragraph is None


def test_strip_meta_commentary_strips_preamble_and_markdown_header() -> None:
    """The real observed shape from this session: a meta preamble sentence
    immediately followed by a bare markdown bold-header line, both before
    the actual prose. Both leading paragraphs must be stripped."""
    text = (
        "I understand -- let me rephrase the outfit description to be "
        "physically consistent and coherent:\n\n"
        "**Character Description:**\n\n" + REAL_PROSE
    )
    result = strip_meta_commentary(text)
    assert result.changed
    assert result.stripped_text == REAL_PROSE
    assert len(result.removed_preamble_paragraphs) == 2
    assert "rephrase" in result.removed_preamble_paragraphs[0].lower()
    assert result.removed_preamble_paragraphs[1] == "**Character Description:**"


def test_strip_meta_commentary_strips_trailing_edit_commentary() -> None:
    """A closing paragraph explaining what was changed, in first person
    ('I pulled...', 'I kept...'), must be detected and stripped."""
    trailing = (
        "I pulled the outfit details into the description alongside her "
        "skin characteristics. I kept the pose-neutral constraint by "
        "describing only elements that stay true regardless of specific "
        "position."
    )
    text = REAL_PROSE + "\n\n" + trailing
    result = strip_meta_commentary(text)
    assert result.changed
    assert result.stripped_text == REAL_PROSE
    assert result.removed_preamble_paragraphs == []
    assert result.removed_trailing_paragraph == trailing


def test_strip_meta_commentary_strips_both_preamble_and_trailing() -> None:
    text = (
        "I understand -- here's a revised version:\n\n"
        + REAL_PROSE
        + "\n\nI trimmed the description slightly to stay within the "
        "token budget, and I made sure the outfit was still mentioned."
    )
    result = strip_meta_commentary(text)
    assert result.changed
    assert result.stripped_text == REAL_PROSE
    assert result.removed_preamble_paragraphs != []
    assert result.removed_trailing_paragraph is not None


def test_strip_meta_commentary_does_not_flag_long_first_paragraph() -> None:
    """A long leading paragraph (i.e. actual content, not a short meta
    preamble) must never be stripped, even if it happens to end with a
    colon somewhere in the middle -- only paragraphs at/under
    MAX_PREAMBLE_WORDS and ending the paragraph itself with a colon
    qualify."""
    text = REAL_PROSE
    result = strip_meta_commentary(text)
    assert not result.changed


def test_strip_meta_commentary_does_not_flag_fabric_texture_descriptions() -> None:
    """Ordinary descriptive prose describing fabric/setting must not be
    mistaken for meta-commentary just because it contains an unrelated
    word overlapping with the signal lists (calibration against
    over-firing on legitimate prose)."""
    text = (
        "She wears a silky, richly detailed gown that catches the light "
        "as she moves through the quiet room, every fold deliberate and "
        "considered."
    )
    result = strip_meta_commentary(text)
    assert not result.changed


def test_strip_meta_commentary_does_not_flag_third_person_prose_mentioning_edit_words() -> None:
    """A prose paragraph that happens to contain words like 'kept' or
    'added' in ordinary third-person narration (not as first-person
    'I kept'/'I added' edit commentary) must not be flagged."""
    text = (
        REAL_PROSE + "\n\nShe kept her expression calm and added nothing to disturb "
        "the stillness of the room around her."
    )
    result = strip_meta_commentary(text)
    assert not result.changed


def test_strip_meta_commentary_whole_reply_is_wrapper_yields_empty_text() -> None:
    """If every paragraph looks like meta-commentary (no separable real
    content), stripping empties the text entirely -- callers must treat
    this as 'nothing safe to write', not accept an empty string."""
    text = (
        "I understand -- here's a revised version:\n\n"
        "I pulled the outfit details into the description and kept "
        "everything else the same."
    )
    result = strip_meta_commentary(text)
    assert result.changed
    assert result.stripped_text == ""


def test_strip_meta_commentary_caps_leading_paragraphs_stripped() -> None:
    """More than MAX_LEADING_PARAGRAPHS_STRIPPED consecutive short
    header-like leading paragraphs must not all be silently eaten --
    the cap stops stripping at some point rather than looping unbounded."""
    from agent.meta_commentary_lexicon import MAX_LEADING_PARAGRAPHS_STRIPPED

    headers = "\n\n".join(f"**Section {i}:**" for i in range(MAX_LEADING_PARAGRAPHS_STRIPPED + 2))
    text = headers + "\n\n" + REAL_PROSE
    result = strip_meta_commentary(text)
    assert len(result.removed_preamble_paragraphs) == MAX_LEADING_PARAGRAPHS_STRIPPED
