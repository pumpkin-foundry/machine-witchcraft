"""Meta-commentary wrapper detection for the image-job prompt enrichment
pipeline.

Pure data + stdlib `re` module, no imports from any other `agent.*` module
-- same independence convention as `agent/skin_texture_lexicon.py` and
`agent/field_coverage.py` (see either module's docstring for why: each
guardrail checks a genuinely different thing, and cross-importing between
them would create incidental coupling between unrelated checks).

## The failure mode this exists for

Observed twice live in this session, both confirmed real, not a one-off:
the prompt model's reply is not pure descriptive prose -- it is wrapped in
conversational meta-commentary about the edit/writing task itself, e.g.:

  "I understand -- let me rephrase the outfit description to be physically
  consistent and coherent:

  **Character Description:**
  A woman of 37..."

or a reply that ends with a closing paragraph like:

  "...I pulled the outfit details into the description alongside her skin
  characteristics. The physique notes about body shape are more implied
  than explicitly stated..."

Neither the skin-texture avoid-list, the token counter, nor the
field-coverage heuristic catch this -- none of them check "is this text
actually just descriptive prose, or does it contain first-person
commentary about the writing process itself". Left unchecked, the entire
wrapper (preamble and/or trailing paragraph) gets written verbatim into
the `prompt` field and becomes nonsense conditioning text for Flux.

## The heuristic

Two independent, narrowly-scoped detectors, each targeting one of the two
observed shapes:

1. **Leading preamble paragraph(s)** (`_is_meta_preamble_paragraph`):
   flags a paragraph as a stripped-out preamble only if it is SHORT (at
   most `MAX_PREAMBLE_WORDS` words) AND either:
   - ends with a colon and contains at least one of
     `PREAMBLE_SIGNAL_TERMS` (e.g. "understand", "rephrase", "revised"),
     or
   - is itself a bare markdown bold-header line (e.g.
     `**Character Description:**`) with nothing else in the paragraph.
   Leading paragraphs matching either shape are stripped one at a time,
   front to back, up to `MAX_LEADING_PARAGRAPHS_STRIPPED` -- this handles
   the observed real case where a one-line meta preamble immediately
   followed by a markdown section header before the actual prose starts.

2. **Trailing meta paragraph** (`_is_meta_trailing_paragraph`): flags the
   LAST paragraph only (never an earlier one -- this pipeline's prose is
   always a single flowing paragraph per `build_system_prompt`'s hard
   constraints, so a genuine trailing paragraph is itself already
   suspicious) if it contains any of `TRAILING_ACTION_PHRASES` --
   first-person phrases describing an edit/writing action ("I pulled",
   "I kept", "I trimmed", "I removed", ...) rather than describing the
   character.

Both detectors are deliberately narrow, phrase/pattern-based matchers in
this project's established lexicon-module style (see
`agent/skin_texture_lexicon.py`'s module docstring for precedent), not a
generalized NLP classifier.

## False-positive / false-negative tradeoffs

- **False-positive risk is low by design for the trailing detector**:
  every prompt this pipeline generates describes the character in third
  person ("she"/"her") per `build_system_prompt` -- first-person phrasing
  never legitimately appears in this character's own voice, so a
  first-person "I <edit-verb>" phrase is a strong, nearly unambiguous
  signal, not a generic first-person collision risk.
- **False-positive risk for the preamble detector is bounded by the
  length + colon-ending gate**: ordinary descriptive prose paragraphs in
  this pipeline are long (the system prompt targets 350-400 words per
  paragraph) and essentially never end mid-thought with a bare colon --
  a short, colon-terminated paragraph containing an explicit
  writing-process word ("understand", "revised", ...) is a narrow,
  low-collision combination.
- **False-negative risk is accepted, same tradeoff already made for the
  skin-texture avoid-list and field-coverage heuristics**: a wrapper
  phrased in a way that doesn't match `PREAMBLE_SIGNAL_TERMS` or
  `TRAILING_ACTION_PHRASES` (e.g. a first-person sentence using a verb
  not on the curated list) will not be caught here. This is a real,
  useful trip-wire calibrated against the two examples actually observed
  this session, not an exhaustive classifier -- revisit the term lists if
  a new wrapper shape is observed in practice.
"""

import re
from dataclasses import dataclass, field

PREAMBLE_SIGNAL_TERMS: tuple[str, ...] = (
    "understand",
    "rephrase",
    "revised",
    "revision",
    "let me",
    "reworked",
    "integrated",
    "here's a",
    "here is a",
    "here's the",
    "here is the",
)
"""Words/phrases that, combined with a short colon-terminated paragraph
(see `_is_meta_preamble_paragraph`), indicate the prompt model is narrating
the edit rather than starting the actual descriptive prose. Deliberately a
tuple, not a set, for the same deterministic-ordering reason
SKIN_TEXTURE_AVOID_TERMS is a tuple (see agent/skin_texture_lexicon.py)."""

TRAILING_ACTION_PHRASES: tuple[str, ...] = (
    "i pulled",
    "i kept",
    "i trimmed",
    "i removed",
    "i've removed",
    "i added",
    "i've added",
    "i changed",
    "i incorporated",
    "i tried to",
    "i made sure",
    "i ensured",
    "i rewrote",
    "i adjusted",
    "i tweaked",
    "i cut",
    "i dropped",
    "i omitted",
    "i understand",
    "i've kept",
    "i've trimmed",
    "i've integrated",
    "i left out",
)
"""First-person edit/writing-action phrases that, when present in the
LAST paragraph of a reply, mark that paragraph as meta-commentary about
what changed rather than descriptive prose about the character. See the
module docstring's "False-positive risk is low by design" note on why
first-person phrasing is a strong signal in this specific pipeline."""

MAX_PREAMBLE_WORDS = 20
"""A genuine descriptive-prose paragraph in this pipeline targets
350-400 words (see enrich_prompt.py's build_system_prompt); a leading
paragraph this short is never the real content on its own."""

MAX_LEADING_PARAGRAPHS_STRIPPED = 3
"""Safety cap on how many consecutive leading paragraphs
`strip_meta_commentary` will remove -- covers the observed real case of a
one-line meta preamble immediately followed by a markdown section header
(two paragraphs), with one paragraph of headroom, without risking an
unbounded loop eating the entire reply if every paragraph happens to be
short."""

_TERM_PATTERN_CACHE: dict[str, re.Pattern[str]] = {}


def _term_pattern(term: str) -> re.Pattern[str]:
    """Return (and cache) a word-boundary regex for `term`.

    Same lookaround approach as agent/skin_texture_lexicon.py's
    `_term_pattern` (duplicated here rather than imported, per this
    module's independence convention -- see the module docstring).
    """
    pattern = _TERM_PATTERN_CACHE.get(term)
    if pattern is None:
        pattern = re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])")
        _TERM_PATTERN_CACHE[term] = pattern
    return pattern


_BOLD_HEADER_RE = re.compile(r"^\*\*[^*\n]+\*\*:?$")


def _is_meta_preamble_paragraph(paragraph: str) -> bool:
    """True if `paragraph` looks like a leading meta-commentary/header
    line rather than the start of real descriptive prose.

    See the module docstring's heuristic section for the two shapes
    matched: a short colon-terminated sentence containing a
    PREAMBLE_SIGNAL_TERMS phrase, or a bare markdown bold-header line.
    """
    stripped = paragraph.strip()
    if not stripped:
        return False
    if _BOLD_HEADER_RE.match(stripped):
        return True
    word_count = len(stripped.split())
    if word_count > MAX_PREAMBLE_WORDS:
        return False
    if not stripped.endswith(":"):
        return False
    lowered = stripped.lower()
    return any(_term_pattern(term).search(lowered) for term in PREAMBLE_SIGNAL_TERMS)


def _is_meta_trailing_paragraph(paragraph: str) -> bool:
    """True if `paragraph` (expected to be the LAST paragraph of a reply)
    contains a first-person edit-action phrase from
    TRAILING_ACTION_PHRASES."""
    stripped = paragraph.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    return any(_term_pattern(phrase).search(lowered) for phrase in TRAILING_ACTION_PHRASES)


@dataclass
class MetaCommentaryStripResult:
    """Outcome of `strip_meta_commentary`.

    Attributes:
        stripped_text: `text` with any detected leading/trailing
            meta-commentary paragraphs removed. Equal to the original
            (whitespace-normalized to "\\n\\n"-joined paragraphs) `text`
            if nothing was detected.
        removed_preamble_paragraphs: The leading paragraph(s) removed, in
            the order they appeared (front to back). Empty if none were
            detected.
        removed_trailing_paragraph: The trailing paragraph removed, or
            `None` if none was detected.
    """

    stripped_text: str
    removed_preamble_paragraphs: list[str] = field(default_factory=list)
    removed_trailing_paragraph: str | None = None

    @property
    def changed(self) -> bool:
        """True if anything was actually removed."""
        return bool(self.removed_preamble_paragraphs) or self.removed_trailing_paragraph is not None


def strip_meta_commentary(text: str) -> MetaCommentaryStripResult:
    """Detect and remove leading/trailing meta-commentary paragraphs from
    `text`.

    Splits `text` into paragraphs on blank lines, strips any leading
    paragraphs matching `_is_meta_preamble_paragraph` (up to
    `MAX_LEADING_PARAGRAPHS_STRIPPED`), then checks whatever paragraph is
    now last for `_is_meta_trailing_paragraph` and removes it too if it
    matches. Does not inspect paragraphs in between -- this pipeline's
    prose is always meant to be a single flowing paragraph (see
    `enrich_prompt.py`'s `build_system_prompt`), so a genuine middle
    paragraph is not a shape this detector targets.

    If stripping would remove every paragraph (the whole reply looked
    like wrapper text, e.g. a single meta-commentary paragraph with no
    separate descriptive content), `stripped_text` is returned as an
    empty string -- callers (see `enrich_prompt.py`'s
    `enforce_meta_commentary_guardrail`) must treat that as "nothing safe
    to write", not silently accept it.

    Args:
        text: The candidate reply text to check.

    Returns:
        A MetaCommentaryStripResult describing what (if anything) was
        removed.
    """
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paragraphs:
        return MetaCommentaryStripResult(stripped_text=text)

    removed_preamble: list[str] = []
    while (
        paragraphs
        and len(removed_preamble) < MAX_LEADING_PARAGRAPHS_STRIPPED
        and _is_meta_preamble_paragraph(paragraphs[0])
    ):
        removed_preamble.append(paragraphs.pop(0))

    removed_trailing: str | None = None
    if paragraphs and _is_meta_trailing_paragraph(paragraphs[-1]):
        removed_trailing = paragraphs.pop()

    return MetaCommentaryStripResult(
        stripped_text="\n\n".join(paragraphs),
        removed_preamble_paragraphs=removed_preamble,
        removed_trailing_paragraph=removed_trailing,
    )
