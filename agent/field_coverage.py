"""Coarse, best-effort field-coverage heuristic for the image-job prompt
enrichment pipeline.

Pure data + stdlib-`re`-only module, independent from
`agent/skin_texture_lexicon.py` for the same
reason that module documents keeping itself apart from other term lists: this checks a
completely different thing (did an entire job-config field's content get
dropped from the paraphrase) and importing across these modules would
create incidental coupling between unrelated checks.

## Why this is fundamentally different from the avoid-list / token-count
checks

`agent/skin_texture_lexicon.py`'s avoid-list and `enrich_prompt.py`'s token
counter both check against something exact and deterministic: a fixed
phrase list, or a real tokenizer's integer count. There is no equivalent
here. A job-config field like
`physique: "soft, curvy, mature body shape, heavy bottomed, natural
proportions"` is meant to be *paraphrased*, not quoted -- the prompt model is
explicitly instructed to write prose "in the character's own voice", not
copy field values verbatim. Substring-matching the raw field string against
the final prompt would produce constant false negatives (a faithful
paraphrase almost never contains the field's exact wording) and would be
actively counterproductive as a guardrail.

## The heuristic

For each non-empty field, this module:
1. Tokenizes the field's text into words, drops a curated stopword set
   (articles, pronouns, prepositions, auxiliary verbs, generic quantifiers)
   and any token shorter than `_MIN_CONTENT_WORD_LEN`, and reduces the
   survivors to a coarse "stem" via simple suffix-stripping (see `_stem` --
   deliberately not a real stemming library; that's overkill for this
   project's existing lightweight-module convention, see
   `agent/skin_texture_lexicon.py`'s module docstring for precedent).
2. Does the same tokenize/stopword/stem pipeline on the candidate final
   prompt text.
3. Computes `field_coverage_ratio`: the fraction of the field's content-word
   stems that also appear somewhere in the prompt's content-word stems.

A field with a ratio at or below `FIELD_COVERAGE_THRESHOLD` is flagged as
"possibly dropped entirely" -- this is deliberately a coarse trip-wire, not
a paraphrase-quality scorer. It cannot and does not attempt to verify that
a *covered* field was paraphrased faithfully, only that at least a
minimal, recognizable fraction of its content words survived somewhere in
the final text.

## Threshold reasoning

`FIELD_COVERAGE_THRESHOLD = 0.2` (20%). Typical job-config field values in
this pipeline run roughly 2-6 content words after stopword filtering. At
20%, a field with 5 content words needs at least 1 to survive
(recognizably, post-stemming) somewhere in the prompt to avoid being
flagged; a field with 1-2 content words is effectively an all-or-nothing
check either way, which is appropriate -- there's no meaningful partial
credit to compute for e.g. `outfit: "topless"`. This is a defensible low
bar chosen to catch the "entire field silently vanished" failure mode this
guardrail exists for, not tuned against any specific pass-rate target;
revisit if it proves too noisy or too permissive in practice.

## Accepted false positives and false negatives (same tradeoff already made
for the skin-texture avoid-list, in the opposite direction)

- **False negatives (missed drops):** a field can score above threshold
  because a handful of its content words happen to also appear in the
  prompt for an unrelated reason (e.g. a shared common word neither list
  intended as a signal), even though the field's actual substance was
  dropped.
- **False positives (flagging content that WAS covered):** a field can be
  faithfully paraphrased entirely through synonyms this module's crude
  suffix-stripping and fixed stopword list don't recognize as related
  (e.g. `mood: "somber"` paraphrased as "melancholic" -- no word-stem
  overlap at all, despite being a perfectly faithful paraphrase).

Both are expected and acceptable: this is a coarse "did this get dropped"
trip-wire for a human to glance at, exactly like the skin-texture
avoid-list's warn-only matching, not a claim that a passing check proves
faithfulness or that a flagged field is actually wrong.
"""

import re

FIELD_COVERAGE_THRESHOLD = 0.2
"""See the module docstring's "Threshold reasoning" section."""

_MIN_CONTENT_WORD_LEN = 3

# Suffixes checked longest-first so e.g. "ing" is stripped before a shorter
# suffix could partially match inside it. "s" is checked last and guarded
# separately in _stem() against words ending in a double "s" (see there).
_SUFFIXES: tuple[str, ...] = ("ing", "edly", "ed", "ies", "es", "ly", "s")

# Curated, not exhaustive -- function words (articles, pronouns,
# prepositions, conjunctions, auxiliary/modal verbs, generic quantifiers)
# that carry no field-specific content on their own. Deliberately does NOT
# use an NLP stopword-list dependency (nltk, spacy) -- this project's
# established convention (see agent/skin_texture_lexicon.py) is a curated
# fixed list + simple tokenization for lightweight lexicon-style checks.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "nor",
        "so",
        "yet",
        "for",
        "of",
        "in",
        "on",
        "at",
        "to",
        "from",
        "by",
        "with",
        "without",
        "as",
        "into",
        "onto",
        "over",
        "under",
        "above",
        "below",
        "between",
        "through",
        "during",
        "before",
        "after",
        "while",
        "about",
        "against",
        "than",
        "then",
        "once",
        "here",
        "there",
        "up",
        "down",
        "out",
        "off",
        "again",
        "further",
        "because",
        "if",
        "unless",
        "until",
        "since",
        "although",
        "though",
        "when",
        "where",
        "why",
        "how",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "it's",
        "her",
        "hers",
        "his",
        "him",
        "their",
        "theirs",
        "they",
        "them",
        "she",
        "he",
        "we",
        "us",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "i",
        "me",
        "my",
        "mine",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "must",
        "shall",
        "not",
        "no",
        "only",
        "own",
        "same",
        "such",
        "too",
        "very",
        "just",
        "also",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "any",
        "all",
        "one",
        "two",
    }
)


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokenization: runs of letters/apostrophes only.

    Deliberately drops digits and punctuation entirely -- job-config field
    text and generated prose in this pipeline are free-form descriptive
    English, not data with meaningful standalone numbers.
    """
    return re.findall(r"[a-z']+", text.lower())


def _stem(word: str) -> str:
    """Reduce `word` to a coarse stem via simple suffix-stripping.

    Not a real stemming algorithm (Porter/Snowball) -- deliberately, per
    this module's docstring: a curated fixed-rule approach matches this
    project's existing lightweight lexicon-module convention and avoids
    adding a new dependency for a coarse heuristic that doesn't need
    linguistic precision.

    Guards against stripping a trailing "s" off a word that ends in a
    double "s" (e.g. "dress", "kiss", "glass") -- naively stripping would
    truncate to a 1-2 character fragment that then spuriously fails to
    match its own plural form's stem (e.g. "dresses" correctly stems to
    "dress" via the "es" suffix, so an unguarded "s" strip on "dress"
    itself would produce the mismatched "dres").
    """
    for suffix in _SUFFIXES:
        if suffix == "s" and word.endswith("ss"):
            continue
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_CONTENT_WORD_LEN:
            return word[: -len(suffix)]
    return word


def content_word_stems(text: str) -> frozenset[str]:
    """Return the set of content-word stems in `text`.

    Content word = tokenized, not a stopword, and at least
    `_MIN_CONTENT_WORD_LEN` characters long. Case-insensitive by
    construction (`_tokenize` lowercases first).
    """
    return frozenset(
        _stem(word)
        for word in _tokenize(text)
        if word not in _STOPWORDS and len(word) >= _MIN_CONTENT_WORD_LEN
    )


def field_coverage_ratio(field_value: str, prompt_text: str) -> float | None:
    """Fraction of `field_value`'s content-word stems present in
    `prompt_text`'s content-word stems.

    Returns:
        `None` if `field_value` has zero content words after stopword
        filtering (e.g. a field value that's entirely function words, or
        empty) -- there is nothing meaningful to check, so callers should
        treat this as trivially covered rather than flagging it.
        Otherwise a float in [0.0, 1.0].
    """
    field_stems = content_word_stems(field_value)
    if not field_stems:
        return None
    prompt_stems = content_word_stems(prompt_text)
    matched = sum(1 for stem in field_stems if stem in prompt_stems)
    return matched / len(field_stems)


def find_uncovered_fields(
    fields: dict[str, str],
    prompt_text: str,
    threshold: float = FIELD_COVERAGE_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """Check each of `fields` against `prompt_text` and return the ones at
    or below `threshold`.

    Args:
        fields: Mapping of field name -> field value. Callers are expected
            to have already filtered out empty/unset fields (this module
            has no opinion on which job-config keys matter -- see
            enrich_prompt.py's `_job_context_fields` for that).
        prompt_text: The candidate final prompt text to check coverage
            against.
        threshold: See `FIELD_COVERAGE_THRESHOLD`'s docstring.

    Returns:
        A list of `(field_name, field_value, ratio)` tuples for every
        field whose coverage ratio is `<= threshold`, in the same order as
        `fields`. Fields with no content words (see
        `field_coverage_ratio`'s `None` case) are never flagged -- there's
        nothing to have dropped.
    """
    flagged: list[tuple[str, str, float]] = []
    for name, value in fields.items():
        ratio = field_coverage_ratio(value, prompt_text)
        if ratio is not None and ratio <= threshold:
            flagged.append((name, value, ratio))
    return flagged
