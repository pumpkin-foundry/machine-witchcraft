"""Skin-texture avoid-list and emphasis-list for the image-job prompt
enrichment pipeline.

Pure data module: stdlib `re` only, no imports from any other `agent.*`
module. Used by `enrich_prompt.py` to (a) instruct the prompt model (Gemma 4)
not to write airbrushed/plastic-skin language when generating a job's `prompt`
field, and (b) catch it after the fact if the model ignores that instruction
(LLMs do not reliably honor negative instructions in a system prompt).

Also carries SKIN_TEXTURE_EMPHASIS_TERMS, the positive-emphasis counterpart
to the avoid-list: vocabulary the prompt model is nudged *toward* rather than
away from. This stays in the same module as the avoid-list (rather than the
sibling `agent/positive_framing.py` module added alongside it) because both
lists describe the same domain -- skin texture -- and are two sides of the
same instruction, unlike `positive_framing.py`'s general
prefer-affirmative-over-negated-phrasing principle, which applies to
clothing/grooming/etc. as much as skin and would be out of place bolted onto
a module named for skin texture specifically. Unlike the avoid-list, there is
no `find_skin_texture_emphasis_matches()` matcher here: nothing in this
pipeline needs to detect *absence* of emphasis vocabulary (the task
description is explicit these terms are "not required every time"), so no
consumer exists for one -- adding one anyway would be a matcher nobody
calls, the exact "green suite with no real signal" pattern this project has
flagged before in other term-list modules.

Deliberately independent from any video-pipeline term-matching module
(the former `agent/prompt_lexicons.py`, MAC-18, removed in Phase 1 Inc 0):
that module was scoped to video-shot validation and importing from it here
would have created an accidental runtime coupling between the image and video
enrichment pipelines. If both pipelines eventually need the exact same
avoid-list, that should be a conscious shared-module refactor, not an
incidental import from one pipeline into the other.
"""

import re

SKIN_TEXTURE_AVOID_TERMS: tuple[str, ...] = (
    "smooth skin",
    "flawless skin",
    "poreless",
    "plastic skin",
    "porcelain skin",
    "airbrushed",
    "retouched",
    "polished skin",
    "glossy skin",
    "glowing skin",
    "perfect skin",
    "blemish-free",
    "silky smooth",
    "doll-like skin",
    "waxy skin",
    "over-smoothed",
)
"""Phrases that contradict persona_1's style_register ("natural skin pores...
visible natural skin marks and imperfections") and similar unretouched-skin
character configs.

Deliberately a tuple, not a set/frozenset: set iteration order would make
the rendered system-prompt instruction (see `build_skin_texture_instruction`)
non-deterministic across runs, which would break golden-string tests and
make the instruction text harder to diff in review.

Kept as a flat starting list rather than deduplicated against each other --
none of these are true duplicates (each names a distinct visual failure
mode: "poreless" vs. "plastic skin" vs. "over-smoothed" are all things a
diffusion/LLM pipeline produces somewhat independently), so nothing was
removed. Two entries carry elevated false-positive risk worth flagging
rather than silently accepting:
  - "silky smooth" can legitimately describe fabric/outfit texture (e.g.
    "a silky smooth negligee"), not skin.
  - "glowing skin" is adjacent to ordinary lighting-mood prose (e.g. a
    sunset "glowing" scene) but the two-word phrase itself only matches
    when "glowing" and "skin" are directly adjacent, which sharply narrows
    the collision surface.
Both are accepted as-is because this lexicon is consumed in WARN-ONLY mode
(see `enrich_prompt.py`'s post-generation check) -- a false positive costs a
log line for a human to glance at, not a rejected/rewritten prompt, so the
usual high bar this project applies to hard-reject lexicons (see
the former prompt_lexicons HUMAN_ANATOMY_TERMS collision notes) does not
apply with the same weight here. Revisit if this list is ever wired into a
hard-reject/auto-strip path.
"""

SKIN_TEXTURE_EMPHASIS_TERMS: tuple[str, ...] = (
    "natural skin pores",
    "visible skin texture",
    "realistic skin imperfections",
    "subtle skin marks",
    "natural body asymmetry",
    "freckles",
    "natural skin tone variation",
    "authentic unretouched texture",
    "fine body hair",
    "natural blemishes",
    "stretch marks",
    "birthmarks",
    "natural muscle definition",
    "realistic subsurface skin detail",
)
"""Positive-emphasis counterpart to SKIN_TEXTURE_AVOID_TERMS: vocabulary
the prompt model (Gemma 4) is nudged *toward* using where contextually
appropriate, not a required checklist for every prompt -- shipped as-given
from the task spec, unchanged. Considered for removal, kept anyway:
  - "natural skin pores" / "visible skin texture" / "realistic skin
    imperfections" / "subtle skin marks" / "natural blemishes" overlap
    conceptually (all describe departures from airbrushed perfection), but
    each names a distinct visual register (pore-level detail vs. broad
    texture vs. named imperfections vs. fine marks vs. blemishes
    specifically) -- same reasoning SKIN_TEXTURE_AVOID_TERMS's docstring
    already applies to its own near-duplicates, so nothing was collapsed.
  - "authentic unretouched texture" is the direct positive mirror of the
    avoid-list's "over-smoothed"/"retouched" entries -- intentionally kept
    even though it's close to "realistic skin imperfections" in register.
No word-boundary matcher is provided for this list -- see the module
docstring for why.
"""

SKIN_TEXTURE_AVOID_SAMPLE_TERMS: tuple[str, ...] = (
    "airbrushed",
    "poreless",
    "plastic skin",
    "over-smoothed",
)
"""A short, representative sample of SKIN_TEXTURE_AVOID_TERMS used only in
the rendered prompt-facing instruction text (`build_skin_texture_instruction`)
-- NOT the enforcement source of truth. That remains SKIN_TEXTURE_AVOID_TERMS
in full, checked post-generation by `find_skin_texture_matches` and retried
via `enrich_prompt.py`'s `enforce_skin_texture_guardrail`.

These four were picked to cover the distinct failure-mode categories
SKIN_TEXTURE_AVOID_TERMS's own docstring already identifies -- "airbrushed"
(the glossy/polished-skin family), "poreless", "plastic skin", and
"over-smoothed" -- so the shortened instruction still names one concrete
example from each category the full list spans, rather than an arbitrary
four-term slice. The instruction text itself states the general principle
("or anything else implying flawlessly retouched, synthetic-looking skin")
to cover everything not named explicitly.
"""

SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS: tuple[str, ...] = (
    "natural skin pores",
    "visible skin texture",
    "authentic unretouched texture",
    "natural blemishes",
)
"""A short, representative sample of SKIN_TEXTURE_EMPHASIS_TERMS used only in
the rendered prompt-facing instruction text
(`build_skin_texture_emphasis_instruction`) -- this list has no enforcement
counterpart at all (see the module docstring's explanation of why no
`find_skin_texture_emphasis_matches()` exists), so there is no "source of
truth" concern here the way there is for the avoid-list's sample -- this is
purely about keeping the rendered text short.

Picked to span the distinct registers SKIN_TEXTURE_EMPHASIS_TERMS's own
docstring already identifies: "natural skin pores" (pore-level detail),
"visible skin texture" (broad texture), "authentic unretouched texture" (the
direct positive mirror of the avoid-list's "over-smoothed"/"retouched"), and
"natural blemishes" (named imperfections).
"""

_TERM_PATTERN_CACHE: dict[str, re.Pattern[str]] = {}


def _term_pattern(term: str) -> re.Pattern[str]:
    """Return (and cache) a word-boundary regex for `term`.

    Same lookaround approach as the former prompt_lexicons contains_term:
    plain `\\b` treats a hyphen as a word boundary, so a naive pattern would
    match "smooth" inside "over-smoothed"-adjacent compounds or similar.
    Reject matches directly adjacent to a hyphen or another word character
    on either side.
    """
    pattern = _TERM_PATTERN_CACHE.get(term)
    if pattern is None:
        pattern = re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])")
        _TERM_PATTERN_CACHE[term] = pattern
    return pattern


def find_skin_texture_matches(text: str) -> list[str]:
    """Return every SKIN_TEXTURE_AVOID_TERMS entry present in `text`.

    Case-insensitive, whole-word/phrase matching (see `_term_pattern`) --
    e.g. "poreless" will not match inside an unrelated longer word, and
    "smooth skin" only matches when both words appear adjacently as written.

    Args:
        text: Text to search, e.g. a generated `prompt` field value.

    Returns:
        The subset of SKIN_TEXTURE_AVOID_TERMS found in `text`, in
        SKIN_TEXTURE_AVOID_TERMS order (not order of appearance in `text`).
        Empty list if none matched.
    """
    lowered = text.lower()
    return [term for term in SKIN_TEXTURE_AVOID_TERMS if _term_pattern(term).search(lowered)]


def build_skin_texture_instruction() -> str:
    """Render the system-prompt instruction steering the prompt model away from
    airbrushed/plastic-skin language.

    Kept as a single short paragraph rather than a bulleted rule list, to
    match build_system_prompt's existing "light-touch instructions" framing
    for this model family (see enrich_prompt.py's build_system_prompt
    docstring) -- one more instruction block, not a second rules stack.

    Renders SKIN_TEXTURE_AVOID_SAMPLE_TERMS (a 4-term representative sample),
    not the full 16-term SKIN_TEXTURE_AVOID_TERMS -- the system prompt had
    grown too long, and the full list is not needed here to be effective:
    `find_skin_texture_matches` checks the actual reply against the FULL
    list after generation regardless of what this instruction text says, and
    `enrich_prompt.py`'s `enforce_skin_texture_guardrail` auto-retries with
    the exact violating term(s) named if anything slips through. This text
    is the front-loaded nudge, not the enforcement mechanism.
    """
    term_list = ", ".join(SKIN_TEXTURE_AVOID_SAMPLE_TERMS)
    return (
        "Never use words or phrases like these when describing skin: "
        f"{term_list} -- or anything else implying flawlessly perfected, "
        "synthetic-looking skin. This character's skin should read as "
        "natural and unretouched, not airbrushed or artificially "
        "perfected -- actively prefer language describing visible pores, "
        "natural skin texture, and realistic imperfections instead (e.g. "
        "'visible skin pores', 'natural texture with faint marks', 'a few "
        "subtle blemishes')."
    )


def build_skin_texture_emphasis_instruction() -> str:
    """Render the system-prompt instruction pointing the prompt model toward
    SKIN_TEXTURE_EMPHASIS_TERMS, the positive counterpart to the avoid-list.

    Framed as vocabulary to draw from "where it fits the scene", not a
    per-prompt checklist -- same single-short-paragraph shape as
    build_skin_texture_instruction, for the same reason (this model family
    performs best with light-touch instructions, not a dense rules stack).

    Renders SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS (a 4-term representative
    sample), not the full 14-term SKIN_TEXTURE_EMPHASIS_TERMS, for the same
    system-prompt-length reason as build_skin_texture_instruction. Unlike
    the avoid-list, there is no post-generation enforcement to fall back on
    here (see the module docstring) -- that is fine, since this list was
    never a hard requirement to begin with ("not required every time"), only
    ever a nudge, and a shorter nudge is still a nudge.
    """
    term_list = ", ".join(SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS)
    return (
        "When a scene calls for skin detail, draw from vocabulary like this "
        f"where it fits: {term_list} -- and similar language in that same "
        "register. Use these as inspiration, not a checklist to exhaust in "
        "every prompt -- the goal is skin that reads as a real, specific "
        "body rather than a generic one."
    )
