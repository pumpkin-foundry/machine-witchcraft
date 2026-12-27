"""Positive-framing instruction for the image-job prompt enrichment pipeline.

Pure data module: no imports from any other `agent.*` module (same
independence convention as `agent/skin_texture_lexicon.py`). Provides a
single system-prompt instruction telling the prompt model (Gemma 4) to state
a desired condition directly rather than negating an unwanted one -- e.g.
prefer "topless, bare skin" over "no clothing"; prefer "clean shaven" over
"no stubble".

Why this exists as its own module rather than living inside
`agent/skin_texture_lexicon.py`: the underlying research finding is general
to *any* removal/absence concept this pipeline's prompts describe (clothing,
grooming, makeup, jewelry, watermarks/text artifacts -- not just skin), and
is worded as a general instruction with no fixed term list of its own.
Bolting a general principle onto a module whose docstring and name are
scoped to skin texture specifically would blur that module's boundary for
no benefit; a same-shaped sibling module keeps both single-purpose and
independently testable, matching this pipeline's existing pattern of
narrowly-scoped instruction modules (skin_texture_lexicon.py) composed
together at the single injection point in `enrich_prompt.py`'s
`build_system_prompt()`.

Why this matters more here than in a typical Stable Diffusion pipeline:
this project's ComfyUI graph pins `KSampler.cfg` to `1.0` for Flux's
guidance-distilled sampling, which makes the negative-conditioning input
inert (see docs/superpowers/specs/2026-09-16-clothing-segmentation-regions.md
section on the region sampler having "no working negative prompt"). There is
no negative-prompt backstop here -- everything has to work through how the
positive prompt is worded. Separately (and independent of that cfg=1.0
finding), negated phrasing in a positive prompt has also been observed
empirically in this project to read weakly and sometimes reinforce the
negated concept rather than suppress it: a region prompt using "completely
bare skin, no clothing" failed to remove a garment, while a prompt using
direct positive assertions ("topless, bare naked chest, fully exposed bare
breasts") succeeded, with "no bra/no top" only as secondary reinforcement
alongside the positive assertions, not carrying the instruction alone.
"""


def build_positive_framing_instruction() -> str:
    """Render the system-prompt instruction steering the prompt model toward
    affirmative phrasing instead of negation when a job calls for the
    absence or removal of something.

    Kept as a single short paragraph (same shape as
    agent/skin_texture_lexicon.py's instruction builders) -- this is a "do
    this" instruction, not another prohibition list, which matches the
    research finding it's built on: concise, structured system-prompt
    instructions outperform long prohibition lists for this model family.
    """
    return (
        "When a scene calls for the absence or removal of something "
        "(clothing, stubble, makeup, jewelry, anything else), state the "
        "resulting condition directly instead of negating what's missing -- "
        "say 'topless, bare skin' rather than 'no clothing', 'clean shaven' "
        "rather than 'no stubble'. Direct assertions render reliably; "
        "negated phrasing does not. A negation can still appear as a short "
        "secondary reinforcement after the positive statement, never as the "
        "only way the condition is described."
    )
