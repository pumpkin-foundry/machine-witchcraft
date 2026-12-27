#!/usr/bin/env python3
"""Interactive chat with the prompt model (Gemma 4) -> accept -> write into a job config's 'prompt' field.

Bypasses Cline/any orchestrating model entirely. This opens a real back-and-forth
conversation with Gemma 4 (full context carried across turns, not one-shot
calls) so you can iterate freely -- ask for something, react to it, ask for
changes, keep going as long as you want. At any point, accept the model's most
recent reply and it gets written into the target job config file (e.g.
prompt.json / prompt_capybara.json) as the 'prompt' field.

Usage:
    python3 enrich_prompt.py --config prompt_capybara.json

    # optionally seed the first message instead of typing it interactively
    python3 enrich_prompt.py --config prompt_capybara.json --text "she is sleeping under a blanket, cozy morning vibe"

In-chat commands:
    /accept   (or /apply, /use)  -- write the model's last reply into the config and exit
    /quit     (or /exit)         -- exit without writing anything
"""

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.characters import load_character
from agent.field_coverage import FIELD_COVERAGE_THRESHOLD, find_uncovered_fields
from agent.meta_commentary_lexicon import strip_meta_commentary
from agent.positive_framing import build_positive_framing_instruction
from agent.skin_texture_lexicon import (
    build_skin_texture_emphasis_instruction,
    build_skin_texture_instruction,
    find_skin_texture_matches,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
GEMMA_MODEL = "huihui_ai/gemma-4-abliterated:26b"
# Backwards-compatible alias for callers/tests importing ROCINANTE_MODEL.
ROCINANTE_MODEL = GEMMA_MODEL

ACCEPT_COMMANDS = {"/accept", "/apply", "/use"}
QUIT_COMMANDS = {"/quit", "/exit"}
FORCE_COMMANDS = {"/force"}

# Off-by-one, documented: attempt 1 is the reply already in hand at /accept
# time (the original generation, not a retry). Attempts 2 and 3 are
# corrective retries sent to the prompt model naming the specific violating
# term(s). If attempt 3 still violates, enforce_skin_texture_guardrail stops
# and reports failure rather than retrying indefinitely -- see its docstring.
MAX_SKIN_TEXTURE_ATTEMPTS = 3

# Same off-by-one shape as MAX_SKIN_TEXTURE_ATTEMPTS: attempt 1 is the reply
# already in hand, attempts 2..3 are corrective "trim it down" retries.
MAX_TOKEN_COUNT_ATTEMPTS = 3

# Same off-by-one shape again: attempt 1 is the reply already in hand,
# attempts 2..3 are corrective "make sure this content is present" retries.
# Kept at the same cap as the other two guardrails for consistency, not
# because field-coverage retries are expected to need more attempts --
# see enforce_field_coverage_guardrail's docstring for why this one is a
# coarser, heuristic signal than the other two.
MAX_FIELD_COVERAGE_ATTEMPTS = 3

# Unlike the other three caps, this one is rarely expected to be spent on
# real network retries at all -- enforce_meta_commentary_guardrail's
# primary mechanism is programmatic stripping (see its docstring for why
# that's preferred over asking the prompt model to "just don't do that", which
# risks reintroducing the same wrapper habit). The cap only matters for
# the fallback case where stripping would remove the entire reply (no
# recoverable descriptive content at all), which is when a real
# corrective retry to the prompt model happens. Same off-by-one shape as the
# other three regardless, for consistency: attempt 1 is the reply already
# in hand, attempts 2..3 are corrective retries.
MAX_META_COMMENTARY_ATTEMPTS = 3

# The list of job-config fields that are already-fixed context for this
# shot (never generated/written by this file -- see _job_context_fields'
# docstring). Single source of truth shared by _job_fields_summary (system
# prompt rendering) and the field-coverage guardrail (post-generation
# check), so the two can never silently drift apart.
JOB_CONTEXT_FIELDS: tuple[str, ...] = (
    "outfit",
    "accessories",
    "tattoos",
    "physique",
    "pose",
    "expression",
    "setting",
    "mood",
    "camera",
)

# 512 tokens is a SOFT quality ceiling, not a hard technical wall. Verified
# directly on the live ComfyUI pod (its actual running process, not a stale
# sibling checkout): the T5XXLTokenizer there is configured with
# max_length=99999999 -- there is no truncation and a longer prompt will not
# error or crash. The ceiling exists because 512 tokens is roughly T5-XXL's
# training-distribution sweet spot, and Flux's attention adherence measurably
# dilutes toward the tail of much longer prompts. Frame any user-facing
# message around this as "trim for quality", never "will fail/crash
# otherwise".
MAX_PROMPT_TOKENS = 512

# google/t5-v1_1-xxl is the same T5-XXL tokenizer family ComfyUI's
# T5XXLTokenizer wraps for Flux, so counts here match what the real pipeline
# would produce -- this loads only the tokenizer (vocab/merges, a few MB),
# never the ~11B-parameter T5-XXL text-encoder weights, so it's cheap enough
# to run on a CPU-only laptop with no local GPU. It's already present in this
# machine's HF cache (confirmed via `~/.cache/huggingface/hub`), so
# from_pretrained() resolves from disk in ~1-2s with no network round trip
# in the common case; see _get_tokenizer() for the offline-first fallback
# order if that cache ever goes missing (e.g. a fresh checkout/machine).
TOKEN_COUNT_TOKENIZER_MODEL = "google/t5-v1_1-xxl"

# Quoted deliberately (not `from __future__ import annotations`, which
# would change evaluation semantics for the whole module): the real type
# is only imported under TYPE_CHECKING, so an unquoted annotation would
# raise NameError at runtime when this module loads.
_tokenizer_cache: "PreTrainedTokenizerFast | None" = None  # noqa: UP037


# Deliberately content-neutral placeholders, not a real illustrative example.
# Few-shot examples leak style/content into an LLM's output, not just
# structure -- an earlier version used a real capybara/vector-art example,
# which risked biasing every generation toward that species/style regardless
# of the actual job. Keep every value here abstract so only the JSON SHAPE
# is being communicated.
EXAMPLE_JOB_CONFIG = """{
  "character_id": "<id>",
  "outfit": "<clothing only -- 'none' if nude, otherwise what they're wearing>",
  "accessories": "<jewelry/worn items that aren't clothing, e.g. a necklace or chain>",
  "tattoos": "<any tattoos/markings and exactly where they're placed on the body>",
  "physique": "<body proportions/build, e.g. curvy hourglass figure, full bust, wide hips>",
  "pose": "<body position>",
  "expression": "<facial expression>",
  "setting": "<location/background>",
  "mood": "<lighting/atmosphere/art style>",
  "camera": "<framing/angle>",
  "prompt": "<-- THIS is the field you are writing: one flowing paragraph consistent with the fields above, in the character's own voice/context.>"
}"""


def _get_tokenizer() -> "PreTrainedTokenizerFast":  # noqa: UP037
    """Load (and cache) the real T5-XXL tokenizer used for token counting.

    Imported lazily inside this function, not at module load time -- a
    `/quit`-only session (or any run that never reaches an /accept or a
    chat turn) shouldn't pay transformers' ~0.5s import cost for nothing.

    Tries local_files_only first: this machine already has the tokenizer
    cached (see TOKEN_COUNT_TOKENIZER_MODEL's comment), so the common case
    never touches the network, which matters on a pipeline that otherwise
    has no local GPU and shouldn't have a hidden hard dependency on HF
    connectivity just to count tokens. Falls back to an online fetch only
    if the local cache is missing (e.g. a fresh checkout) -- if that also
    fails, the caller sees the raised exception; count_prompt_tokens does
    not swallow it, since a silently-skipped guardrail is worse than a
    loud one that's temporarily unavailable.
    """
    global _tokenizer_cache
    if _tokenizer_cache is None:
        # mypy (attr-defined): this transformers release (5.17) collapsed
        # T5TokenizerFast into T5Tokenizer via a TokenizersBackend mixin --
        # the name still resolves correctly at runtime (verified directly:
        # `type(tok).__mro__` includes TokenizersBackend) but the bundled
        # type stubs haven't caught up to that restructuring yet.
        from transformers import T5TokenizerFast  # type: ignore[attr-defined,unused-ignore]

        try:
            _tokenizer_cache = T5TokenizerFast.from_pretrained(
                TOKEN_COUNT_TOKENIZER_MODEL, local_files_only=True
            )
        except OSError:
            logger.warning(
                "Tokenizer %r not found in local cache -- falling back to "
                "an online fetch. This is expected once on a fresh "
                "machine/checkout; subsequent runs should hit the cache.",
                TOKEN_COUNT_TOKENIZER_MODEL,
            )
            _tokenizer_cache = T5TokenizerFast.from_pretrained(TOKEN_COUNT_TOKENIZER_MODEL)
    return _tokenizer_cache


def count_prompt_tokens(text: str) -> int:
    """Count `text`'s real token count via the T5-XXL tokenizer.

    This replaces a word-count heuristic that undershot badly on this
    model's florid, punctuation-heavy prose style (a real accepted prompt
    measured at 549 tokens while being only 361 words). Counting for real,
    on CPU, with the actual tokenizer is cheap enough to run on every
    reply (see _get_tokenizer's docstring) and removes the need for
    the prompt model to self-report a token count, which would be unverifiable
    and unreliable.
    """
    tokenizer = _get_tokenizer()
    return len(tokenizer(text)["input_ids"])


def _job_context_fields(job_config: dict[str, Any]) -> dict[str, str]:
    """Return the non-empty JOB_CONTEXT_FIELDS entries from `job_config` as
    a plain str->str mapping.

    Single source of truth for "which job-config fields count as already-
    fixed context", consumed by both `_job_fields_summary` (renders these
    for the system prompt) and the field-coverage guardrail (checks these
    against the final prompt text) -- kept as one function so the two
    can't silently diverge on which fields matter.
    """
    return {key: job_config[key] for key in JOB_CONTEXT_FIELDS if job_config.get(key)}


def _job_fields_summary(job_config: dict[str, Any]) -> str:
    """Render the job config's other already-set fields as readable context lines."""
    fields = _job_context_fields(job_config)
    if not fields:
        return "  (none set yet -- this is a blank slate)"
    return "\n".join(f'  {key}: "{value}"' for key, value in fields.items())


def build_system_prompt(character_id: str, job_config: dict[str, Any]) -> str:
    """Build a character- and job-aware system prompt.

    Without the character profile, the prompt model defaults to describing a
    generic human subject regardless of the actual character -- confirmed by
    testing on the capybara character, which produced human-descriptive text
    (hair, cheekbones, pajama pants) with zero mention of fur/snout/paws.

    Without the job config's other fields (outfit/pose/expression/setting/
    mood/camera), the prompt model has no idea those are already fixed for
    this shot and can write prose that contradicts them (e.g. inventing a
    different outfit than the one already specified).

    The skin-texture avoid-list is now stated twice, deliberately, at two
    different weights -- not redundancy, a front-loaded guardrail:
    1. A one-line bullet in the "Hard constraints" list below, phrased with
       the same directive weight as the list's other non-negotiable rules
       (paragraph shape, token limit, hand simplicity). This is what a
       reader (or the model) skimming just that bullet list sees.
    2. A short representative sample of avoid terms + positive counterpart,
       spliced in right after the hard-constraints block via
       build_skin_texture_instruction / build_skin_texture_emphasis_instruction
       -- elaboration supporting bullet 1, not a separate/lower-weight rule
       of its own. These render only a 3-4 term sample of each full list now
       (system prompt had grown too long) -- the full SKIN_TEXTURE_AVOID_TERMS
       list is still the enforcement source of truth, checked post-generation
       by find_skin_texture_matches and enforced by
       enforce_skin_texture_guardrail below, regardless of what this text
       shows.
    Enforcement no longer stops at "ask nicely and hope": the caller
    (see enforce_skin_texture_guardrail) re-checks the accepted reply
    against SKIN_TEXTURE_AVOID_TERMS and, on a violation, sends a
    corrective follow-up naming the exact offending term(s) before ever
    writing to disk. This system-prompt guardrail is the front-loaded
    first line of defense to keep that retry loop rare in practice, not
    the only mechanism -- LLMs do not reliably honor negative instructions
    in a system prompt every time, so the retry backstop stays.

    Also injects two further instructions built from sibling modules, at
    the same point in the prompt (right after the hard-constraints block,
    following the skin-texture elaboration above):
    - build_skin_texture_emphasis_instruction -- the positive counterpart
      to the avoid-list: vocabulary to draw from, not a checklist.
    - build_positive_framing_instruction -- a general principle (not
      skin-specific) to state a desired condition directly rather than
      negating an unwanted one (e.g. "topless" over "no clothing"). This
      matters more in this pipeline than most: KSampler.cfg is pinned to
      1.0 for Flux, so the negative-conditioning channel is inert and
      everything has to work through positive-prompt wording alone (see
      agent/positive_framing.py's module docstring for the full citation).

    Deliberately NOT adding a third/fourth restatement of the avoid-list
    beyond bullet 1 + the elaboration block: this model family reportedly
    gets stubborn/resistant under dense instruction stacks (see the
    comment on the constraints list below), so "stronger" here means more
    specific and better-placed, not longer or more repetitive.
    """
    # Kept deliberately short and narrative rather than a long rules list --
    # TheDrummer's own guidance for this model family is that it performs
    # best with minimal, light-touch instructions and a good scene to work
    # from, and can get stubborn/resistant against dense instruction stacks.
    # Only the non-negotiable functional constraints stay as hard rules;
    # everything else is framed as context, not command.
    profile = load_character(character_id)
    job_context = _job_fields_summary(job_config)
    return (
        f"You're helping write the descriptive prose for an image of {profile.core_identity}, "
        f"rendered in this style: {profile.style_register}. This is a fictional "
        "character (never a real person) -- NSFW and explicit description is fine "
        "here when the scene calls for it, written with the same direct, vivid "
        "quality as everything else, no hedging or disclaimers.\n\n"
        "A separate system turns your text into the actual image -- you're only "
        "ever writing descriptive prose, never claiming to generate or render "
        "images yourself.\n\n"
        "Hard constraints on the final prompt text:\n"
        "- One flowing paragraph, never a labeled list or itemized breakdown.\n"
        "- Aim for roughly 350-400 words. We check the real token count "
        "(actual tokenizer, not a guess) after you reply and ask for a "
        "trim if you're over the 512-token soft ceiling for prompt "
        "quality -- so this is a target to land close to on the first "
        "try, not something you need to hit exactly.\n"
        "- Never describe body position, limb placement, or specific "
        "physical actions/poses (no 'she leans forward,' 'reclines,' "
        "'reaches toward,' 'stands knee-deep in,' 'one hand on her hip,' "
        "etc.) -- ControlNet pose conditioning fully specifies body "
        "position from a skeleton image for every job in this pipeline, so "
        "restating pose in text duplicates that information and wastes "
        "prompt-token budget that should go to identity/garment/skin "
        "content instead. Directly observed this session to cause content "
        "regressions when violated: describing fabric 'falling open' as "
        "she performed a described motion generalized into unintended "
        "nudity, and re-narrating a 'self-portrait with phone' scene "
        "repeatedly reintroduced hand/arm positioning that conflicted with "
        "the actual ControlNet skeleton. Describe only what stays true "
        "regardless of pose -- garment, jewelry, skin texture, identity "
        "markers, setting, camera style -- and let the skeleton image "
        "alone drive body position.\n"
        "- If a hand happens to be visible, any incidental description of it "
        "(a ring, nail detail, skin texture) stays minimal and unambiguous, "
        "never layered with multiple simultaneous contact points -- an "
        "automated hand-correction pass downstream is reliable on a single "
        "clear hand but can distort ambiguous or overlapping ones. Hand "
        "position itself is governed by the pose-neutral constraint above, "
        "not described in text.\n"
        "- Physical/anatomical details stay consistent with the character "
        "description above, never generic human defaults.\n"
        "- Never use airbrushed/plastic-skin language (a representative "
        "sample is elaborated below); natural skin pores, texture, and "
        "imperfections are required, not optional.\n\n"
        f"{build_skin_texture_instruction()}\n\n"
        f"{build_skin_texture_emphasis_instruction()}\n\n"
        f"{build_positive_framing_instruction()}\n\n"
        "This job's other fields are already fixed -- write prose consistent "
        "with them, don't invent a different outfit/pose/setting/camera unless "
        "the user asks you to change one:\n"
        f"{job_context}\n\n"
        "Your text fills exactly one field ('prompt') in a larger job file "
        "shaped like this (values below are placeholders showing structure "
        "only, not content to imitate):\n"
        f"{EXAMPLE_JOB_CONFIG}"
    )


def chat_with_rocinante(messages: list[dict[str, str]]) -> str:
    """Send the full conversation so far to the prompt model and return its reply."""
    data = {
        "model": ROCINANTE_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.35,
            "top_p": 0.9,
            "repeat_penalty": 1.12,
            "num_predict": 320,
        },
        # No keep_alive override here -- relies on the Ollama daemon's own
        # OLLAMA_KEEP_ALIVE default so the model stays resident across quick
        # back-to-back conversation turns, and unloads on its own shortly
        # after the conversation goes idle.
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
            content = result.get("message", {}).get("content", "")
            return str(content).strip()
    except urllib.error.URLError as e:
        print(f"Error connecting to local Ollama API: {e}", file=sys.stderr)
        sys.exit(1)


def _warn_on_skin_texture_matches(field_name: str, text: str) -> None:
    """Log a warning for every skin-texture avoid-list term found in `text`.

    This is now defense-in-depth logging, not the primary enforcement
    mechanism -- primary enforcement is the retry loop in
    enforce_skin_texture_guardrail, which runs before write_prompt is ever
    called from the normal /accept path and blocks the write entirely on a
    persistent violation. This function still fires unconditionally inside
    write_prompt (including the /force override path) so a violation that
    does reach disk -- deliberately, via /force -- still leaves an audit
    trail in the logs, not silence.
    """
    for term in find_skin_texture_matches(text):
        logger.warning(
            "Skin-texture avoid-list term %r found in field %r -- "
            "contradicts the natural/unretouched skin instruction sent to "
            "the prompt model. Review before using this text.",
            term,
            field_name,
        )


def _build_meta_commentary_corrective_message() -> str:
    """Render the corrective follow-up user message for the fallback case
    where programmatic stripping couldn't recover any real content (the
    whole reply looked like wrapper text).

    Unlike the other three guardrails' corrective messages, this one
    can't name a specific offending phrase to swap -- there's no "the
    rest of the reply is fine, just fix this part" framing available when
    stripping determined there IS no separable rest. Asks for a full
    redo, phrased to explicitly rule out both wrapper shapes (preamble
    and trailing commentary) this guardrail detects.
    """
    return (
        "Your last reply was entirely conversational commentary about the "
        "writing/editing task itself, not descriptive prose about the "
        "character. Please reply with ONLY the descriptive paragraph -- no "
        "preamble like 'here's a revised version:', no markdown headers, "
        "and no closing note explaining what you changed. Just the prose "
        "itself."
    )


@dataclass
class MetaCommentaryGuardrailResult:
    """Outcome of enforce_meta_commentary_guardrail.

    Attributes:
        clean: True if `last_reply` has no detected meta-commentary
            wrapper (whether because none was ever present, or because it
            was successfully stripped) and is safe to write.
        last_reply: The most recent reply text seen -- already stripped
            of any detected wrapper paragraphs when `clean` is True.
            Callers need the un-stripped original even on failure so a
            human can still /force it if they choose to.
        attempts: Total replies checked (1 = the original reply passed
            in, no network retry was needed -- this includes the common
            case where stripping alone resolved it on attempt 1).
        stripped_preamble: Leading paragraph(s) removed from whichever
            reply ended up clean. Empty if none were removed.
        stripped_trailing: The trailing paragraph removed from whichever
            reply ended up clean, or `None` if none was removed.
    """

    clean: bool
    last_reply: str
    attempts: int
    stripped_preamble: list[str] = field(default_factory=list)
    stripped_trailing: str | None = None

    @property
    def was_stripped(self) -> bool:
        """True if this result reflects text with something actually
        removed from it (as opposed to a reply that was already clean)."""
        return bool(self.stripped_preamble) or self.stripped_trailing is not None


def enforce_meta_commentary_guardrail(
    messages: list[dict[str, str]],
    reply: str,
    chat_fn: Callable[[list[dict[str, str]]], str] = chat_with_rocinante,
    max_attempts: int = MAX_META_COMMENTARY_ATTEMPTS,
) -> MetaCommentaryGuardrailResult:
    """Check `reply` for a conversational meta-commentary wrapper (the prompt
    model narrating the edit -- "I understand, here's a revised version:"
    and/or a closing "I pulled X into the description..." paragraph -- instead
    of only writing descriptive prose) and resolve it, preferring programmatic
    stripping over a corrective retry.

    This deliberately does NOT default to "ask the prompt model to rewrite
    it", unlike the other three guardrails -- the observed failure mode here
    is a HABIT (the model reliably wraps its reply in commentary), so a
    corrective retry risks the prompt model reproducing the same habit again
    in its "corrected" reply. Programmatic stripping (see
    agent.meta_commentary_lexicon.strip_meta_commentary) is deterministic
    and doesn't depend on the model complying with an instruction it just
    demonstrated it doesn't reliably follow.

    Loop shape, once per attempt:
    1. Run strip_meta_commentary on the current reply.
    2. If nothing was detected, the reply is already clean -- done.
    3. If something was detected AND real content remains after removing
       it, accept the stripped text directly as the clean result -- no
       network call needed. This is the expected outcome for both
       real-world cases observed this session (isolated leading/trailing
       wrapper paragraphs around otherwise-intact prose).
    4. If something was detected but stripping would remove the ENTIRE
       reply (no separable descriptive content at all), stripping can't
       safely resolve this -- fall back to a corrective retry, same
       attempt-cap shape as the other three guardrails, stopping once
       `max_attempts` replies have all failed this way.

    Args:
        messages: The conversation so far (system + prior turns). Mutated
            in place only if a fallback corrective retry actually runs
            (step 4 above) -- the common case (steps 2-3) never touches
            it, since stripping needs no new model turn.
        reply: The prompt model's most recent reply -- the one about to be
            accepted, already appended to `messages` by the caller.
        chat_fn: Injectable for testing; defaults to the real
            chat_with_rocinante Ollama call.
        max_attempts: Total replies to check before giving up (only
            relevant to the step-4 fallback path).

    Returns:
        A MetaCommentaryGuardrailResult describing the outcome.
    """
    current_reply = reply
    attempt = 1
    while True:
        strip_result = strip_meta_commentary(current_reply)
        if not strip_result.changed:
            return MetaCommentaryGuardrailResult(
                clean=True, last_reply=current_reply, attempts=attempt
            )
        if strip_result.stripped_text.strip():
            return MetaCommentaryGuardrailResult(
                clean=True,
                last_reply=strip_result.stripped_text,
                attempts=attempt,
                stripped_preamble=strip_result.removed_preamble_paragraphs,
                stripped_trailing=strip_result.removed_trailing_paragraph,
            )
        if attempt >= max_attempts:
            return MetaCommentaryGuardrailResult(
                clean=False, last_reply=current_reply, attempts=attempt
            )
        corrective = _build_meta_commentary_corrective_message()
        messages.append({"role": "user", "content": corrective})
        current_reply = chat_fn(messages)
        messages.append({"role": "assistant", "content": current_reply})
        attempt += 1


def _build_corrective_message(violations: list[str]) -> str:
    """Render the corrective follow-up user message naming the exact
    skin-texture avoid-list term(s) found in the prompt model's last reply.

    Named-term correction (rather than a generic "avoid banned language"
    restatement) so the prompt model can make a surgical edit instead of
    rewriting the whole paragraph from scratch, which risks losing
    unrelated content the user already liked.
    """
    quoted = ", ".join(f"'{term}'" for term in violations)
    return (
        f"Your last reply used the phrase(s) {quoted}, which aren't "
        "allowed (they contradict the natural-skin-texture requirement). "
        "Please rewrite keeping everything else the same, without using "
        "that phrase or anything equivalent."
    )


@dataclass
class GuardrailResult:
    """Outcome of enforce_skin_texture_guardrail.

    Attributes:
        clean: True if `last_reply` has no avoid-list violations and is
            safe to write.
        last_reply: The most recent reply text seen, whether or not it's
            clean -- callers need this even on failure so a human can
            still /force it if they choose to.
        attempts: Total replies checked (1 = the original reply passed in,
            no retries were needed).
        violations: Avoid-list terms found in `last_reply`. Empty when
            `clean` is True.
    """

    clean: bool
    last_reply: str
    attempts: int
    violations: list[str] = field(default_factory=list)


def enforce_skin_texture_guardrail(
    messages: list[dict[str, str]],
    reply: str,
    chat_fn: Callable[[list[dict[str, str]]], str] = chat_with_rocinante,
    max_attempts: int = MAX_SKIN_TEXTURE_ATTEMPTS,
) -> GuardrailResult:
    """Check `reply` against the skin-texture avoid-list and, on a
    violation, retry with the prompt model via corrective follow-up messages
    appended to `messages` (mutated in place, same conversation).

    This is the enforcement backstop behind the front-loaded system-prompt
    guardrail in build_system_prompt -- most replies should already be
    clean on the first attempt because of that guardrail; this function
    exists for the cases where the model doesn't comply.

    Attempt counting (see MAX_SKIN_TEXTURE_ATTEMPTS): attempt 1 is `reply`
    itself, already in hand -- no network call. Attempts 2..max_attempts
    are corrective retries, each one real conversation turn (a user
    message naming the violation, appended to `messages`, followed by a
    fresh `chat_fn(messages)` call whose reply is also appended). Retrying
    stops the moment a clean reply is seen, or once `max_attempts` replies
    have all been checked and still violate -- whichever comes first.

    Args:
        messages: The conversation so far (system + prior turns). Mutated
            in place with any corrective user/assistant turns added here,
            so the caller's conversation stays in sync for further chat.
        reply: The prompt model's most recent reply -- the one about to be
            accepted, already appended to `messages` by the caller.
        chat_fn: Injectable for testing; defaults to the real
            chat_with_rocinante Ollama call.
        max_attempts: Total replies to check before giving up.

    Returns:
        A GuardrailResult describing the outcome.
    """
    current_reply = reply
    attempt = 1
    while True:
        violations = find_skin_texture_matches(current_reply)
        if not violations:
            return GuardrailResult(clean=True, last_reply=current_reply, attempts=attempt)
        if attempt >= max_attempts:
            return GuardrailResult(
                clean=False, last_reply=current_reply, attempts=attempt, violations=violations
            )
        corrective = _build_corrective_message(violations)
        messages.append({"role": "user", "content": corrective})
        current_reply = chat_fn(messages)
        messages.append({"role": "assistant", "content": current_reply})
        attempt += 1


def _build_token_count_corrective_message(token_count: int) -> str:
    """Render the corrective follow-up user message naming the exact token
    overage in the prompt model's last reply.

    Names the specific overage (e.g. "37 over") rather than a generic
    "shorten this" instruction, same rationale as
    _build_corrective_message: a precise number lets the prompt model make a
    calibrated trim instead of over- or under-cutting and needing another
    round.
    """
    overage = token_count - MAX_PROMPT_TOKENS
    return (
        f"Your last reply is {token_count} tokens, {overage} over the "
        f"{MAX_PROMPT_TOKENS}-token soft limit for prompt quality (this "
        "won't break anything technically, but shorter prompts render "
        "more reliably). Please trim it by roughly that much -- tighten "
        "the prose, don't cut content wholesale -- keeping everything "
        "else about it the same."
    )


@dataclass
class TokenCountGuardrailResult:
    """Outcome of enforce_token_count_guardrail.

    Attributes:
        clean: True if `last_reply`'s token count is at or under
            MAX_PROMPT_TOKENS and safe to write.
        last_reply: The most recent reply text seen, whether or not it's
            clean -- callers need this even on failure so a human can
            still /force it if they choose to.
        attempts: Total replies checked (1 = the original reply passed in,
            no retries were needed).
        token_count: The real token count of `last_reply`, always
            populated (clean or not) -- this is what makes the actual
            count visible to the operator, rather than relying on
            the prompt model to self-report one.
    """

    clean: bool
    last_reply: str
    attempts: int
    token_count: int


def enforce_token_count_guardrail(
    messages: list[dict[str, str]],
    reply: str,
    chat_fn: Callable[[list[dict[str, str]]], str] = chat_with_rocinante,
    token_counter: Callable[[str], int] = count_prompt_tokens,
    max_attempts: int = MAX_TOKEN_COUNT_ATTEMPTS,
) -> TokenCountGuardrailResult:
    """Check `reply`'s real token count against MAX_PROMPT_TOKENS and, on
    an overage, retry with the prompt model via corrective follow-up messages
    appended to `messages` (mutated in place, same conversation).

    Same retry-loop shape as enforce_skin_texture_guardrail: attempt 1 is
    `reply` itself, already in hand -- no network call. Attempts
    2..max_attempts are corrective retries, each one real conversation
    turn. Retrying stops the moment a reply is at/under the limit, or once
    `max_attempts` replies have all been checked and are still over --
    whichever comes first.

    The token count is printed for every reply checked here (not just the
    final outcome) so the operator sees the real number driving each
    decision, including during retries -- this is the "return token
    count" requirement, satisfied by us counting and displaying it rather
    than trusting the prompt model's own estimate.

    Args:
        messages: The conversation so far (system + prior turns). Mutated
            in place with any corrective user/assistant turns added here,
            so the caller's conversation stays in sync for further chat.
        reply: The prompt model's most recent reply -- the one about to be
            accepted, already appended to `messages` by the caller.
        chat_fn: Injectable for testing; defaults to the real
            chat_with_rocinante Ollama call.
        token_counter: Injectable for testing; defaults to the real
            count_prompt_tokens (T5-XXL tokenizer). Tests inject a fake
            counter to stay independent of the transformers/HF-cache
            dependency and to avoid needing genuinely 512+-token fixture
            strings.
        max_attempts: Total replies to check before giving up.

    Returns:
        A TokenCountGuardrailResult describing the outcome.
    """
    current_reply = reply
    attempt = 1
    while True:
        token_count = token_counter(current_reply)
        print(f"[{token_count} tokens -- soft ceiling is {MAX_PROMPT_TOKENS}]")
        if token_count <= MAX_PROMPT_TOKENS:
            return TokenCountGuardrailResult(
                clean=True, last_reply=current_reply, attempts=attempt, token_count=token_count
            )
        if attempt >= max_attempts:
            return TokenCountGuardrailResult(
                clean=False, last_reply=current_reply, attempts=attempt, token_count=token_count
            )
        corrective = _build_token_count_corrective_message(token_count)
        messages.append({"role": "user", "content": corrective})
        current_reply = chat_fn(messages)
        messages.append({"role": "assistant", "content": current_reply})
        attempt += 1


def _print_field_coverage(fields: dict[str, str], flagged: list[tuple[str, str, float]]) -> None:
    """Print a per-field pass/flag summary, same "operator sees the real
    signal" philosophy as enforce_token_count_guardrail's per-attempt
    token-count print.

    This is a heuristic (see agent/field_coverage.py's module docstring),
    so the raw per-field verdict is printed rather than collapsed into a
    single pass/fail boolean -- a human glancing at this line can judge a
    flagged field in context (e.g. "oh, that's just a synonym, fine")
    instead of trusting the guardrail's own retry/give-up decision blindly.
    """
    if not fields:
        print("[Field coverage: no outfit/pose/etc. fields set on this job -- nothing to check]")
        return
    flagged_by_name = {name: ratio for name, _, ratio in flagged}
    parts = [
        f"{name} FLAGGED ({flagged_by_name[name]:.0%} overlap)"
        if name in flagged_by_name
        else f"{name} OK"
        for name in fields
    ]
    print(f"[Field coverage: {', '.join(parts)}]")


def _build_field_coverage_corrective_message(flagged: list[tuple[str, str, float]]) -> str:
    """Render the corrective follow-up user message naming which job-config
    field(s) appear to be missing from the reply, alongside their original
    text.

    Named-field correction (with the field's own value quoted back), same
    rationale as _build_corrective_message and
    _build_token_count_corrective_message: the prompt model can work the
    specific missing content back into the existing prose instead of guessing
    which of the nine possible fields triggered this or rewriting from scratch.
    Explicitly worded as "doesn't seem to include" / "this is a heuristic
    check" rather than an assertion of fact -- see
    agent/field_coverage.py's module docstring on false positives.
    """
    named = "; ".join(f'{name} ("{value}")' for name, value, _ in flagged)
    return (
        f"Your last reply doesn't seem to include content from these job "
        f"fields (this is a heuristic check, so it may be wrong, but "
        f"please double-check): {named}. Please rewrite to make sure that "
        "content is clearly present somewhere in the prose, keeping "
        "everything else the same."
    )


@dataclass
class FieldCoverageGuardrailResult:
    """Outcome of enforce_field_coverage_guardrail.

    Attributes:
        clean: True if no field was flagged on `last_reply` (or there were
            no non-empty job-context fields to check at all).
        last_reply: The most recent reply text seen, whether or not it's
            clean -- callers need this even on failure so a human can
            still /force it if they choose to.
        attempts: Total replies checked (1 = the original reply passed in,
            no retries were needed).
        flagged_fields: Names of the job-config fields still flagged on
            `last_reply`. Empty when `clean` is True.
    """

    clean: bool
    last_reply: str
    attempts: int
    flagged_fields: list[str] = field(default_factory=list)


def enforce_field_coverage_guardrail(
    job_config: dict[str, Any],
    messages: list[dict[str, str]],
    reply: str,
    chat_fn: Callable[[list[dict[str, str]]], str] = chat_with_rocinante,
    max_attempts: int = MAX_FIELD_COVERAGE_ATTEMPTS,
) -> FieldCoverageGuardrailResult:
    """Check `reply` for job-config fields that appear entirely dropped
    and, on a flag, retry with the prompt model via corrective follow-up messages
    appended to `messages` (mutated in place, same conversation).

    IMPORTANT -- this is a best-effort heuristic, unlike
    enforce_skin_texture_guardrail (exact phrase matching) and
    enforce_token_count_guardrail (a real tokenizer count). See
    agent/field_coverage.py's module docstring in full for the coverage
    algorithm and its accepted false-positive/false-negative tradeoffs. A
    `clean=True` result here means "no field looked entirely dropped by a
    coarse word-stem-overlap check", not "this paraphrase is faithful" --
    and a `clean=False` result can flag a field that a synonym-based
    paraphrase actually did cover faithfully. Treat this the same way the
    skin-texture avoid-list's warn path is treated: a real, useful signal
    worth acting on by default, not an infallible verdict.

    Same retry-loop shape as the other two guardrails: attempt 1 is
    `reply` itself, already in hand -- no network call. Attempts
    2..max_attempts are corrective retries, each one real conversation
    turn. Retrying stops the moment a reply flags no fields, or once
    `max_attempts` replies have all been checked and still flag at least
    one field -- whichever comes first.

    The per-field coverage verdict is printed for every reply checked here
    (not just the final outcome), same rationale as
    enforce_token_count_guardrail's per-attempt token-count print.

    Args:
        job_config: The full job config dict -- only its JOB_CONTEXT_FIELDS
            entries are used (via _job_context_fields).
        messages: The conversation so far (system + prior turns). Mutated
            in place with any corrective user/assistant turns added here,
            so the caller's conversation stays in sync for further chat.
        reply: The prompt model's most recent reply -- the one about to be
            accepted, already appended to `messages` by the caller.
        chat_fn: Injectable for testing; defaults to the real
            chat_with_rocinante Ollama call.
        max_attempts: Total replies to check before giving up.

    Returns:
        A FieldCoverageGuardrailResult describing the outcome.
    """
    fields = _job_context_fields(job_config)
    current_reply = reply
    attempt = 1
    while True:
        flagged = find_uncovered_fields(fields, current_reply, threshold=FIELD_COVERAGE_THRESHOLD)
        _print_field_coverage(fields, flagged)
        if not flagged:
            return FieldCoverageGuardrailResult(
                clean=True, last_reply=current_reply, attempts=attempt
            )
        if attempt >= max_attempts:
            return FieldCoverageGuardrailResult(
                clean=False,
                last_reply=current_reply,
                attempts=attempt,
                flagged_fields=[name for name, _, _ in flagged],
            )
        corrective = _build_field_coverage_corrective_message(flagged)
        messages.append({"role": "user", "content": corrective})
        current_reply = chat_fn(messages)
        messages.append({"role": "assistant", "content": current_reply})
        attempt += 1


@dataclass
class AcceptOutcome:
    """Result of handle_accept: what the caller (main()'s REPL) needs to
    update its own state and decide whether to exit."""

    final_reply: str
    written: bool


def handle_accept(
    config_path: Path,
    messages: list[dict[str, str]],
    last_reply: str,
    chat_fn: Callable[[list[dict[str, str]]], str] = chat_with_rocinante,
    token_counter: Callable[[str], int] = count_prompt_tokens,
) -> AcceptOutcome:
    """Run all four enforcement checks for /accept -- meta-commentary,
    then skin-texture, then token-count, then field-coverage, in that
    order -- and write the result if it comes back clean from all four,
    reporting the outcome either way.

    Order is deliberate, and each guardrail checks the PREVIOUS one's
    *final* settled output, never a version about to be superseded:

    1. Meta-commentary first. Its primary mechanism is programmatic
       stripping, not a corrective rewrite (see
       enforce_meta_commentary_guardrail's docstring for why), but the
       principle is the same as skin-texture running before token-count:
       a wrapper preamble/trailing paragraph can itself contain words
       that would skew every later check -- inflating the token count
       with commentary that was never meant to be prompt text, or
       spuriously satisfying the field-coverage heuristic because the
       wrapper happens to mention a field name (e.g. "I pulled the
       *outfit* details into the description...") while the real prose
       underneath actually dropped that field. Running this first means
       every later guardrail sees only the real candidate prompt text.
    2. Skin-texture second, on meta-commentary's final output. Its
       corrective retries ask the prompt model to swap an exact offending
       phrase, but compliance isn't guaranteed -- a skin-texture
       correction can occasionally cascade into a fuller rewrite that
       changes both token count and field content materially. Running it
       before token-count/field-coverage means neither of those wastes a
       check (or reports a now-stale result) on text that's about to be
       reworded anyway.
    3. Token-count third, on skin-texture's final output. Same reasoning
       in the other direction: a token-count trim could itself drop or
       compress field-specific content, which is exactly what the
       field-coverage guardrail exists to catch -- so it has to run after,
       not before or interleaved with, the trim.
    4. Field-coverage last, on token-count's final output -- the only
       heuristic (non-exact) check of the four, and specifically checking
       for content that any earlier guardrail's own corrective
       rewrite/strip could have (deliberately or not) trimmed away. Its
       own corrective retries are NOT re-checked against the earlier
       three afterward (no fifth pass) -- accepted as a deliberate scope
       boundary rather than building a full fixed-point loop across all
       four; see enforce_field_coverage_guardrail's docstring for why
       this guardrail's signal is coarser than the others to begin with.

    Never writes silently: an auto-stripped/auto-corrected/auto-trimmed/
    auto-revised reply is printed in full before being written (the user
    sees exactly what changed), and a persistent violation/overage/flag
    after the relevant attempt cap is reported clearly with the specifics
    and the two ways forward -- retry again via /accept, or override via
    /force.
    """
    meta_result = enforce_meta_commentary_guardrail(messages, last_reply, chat_fn=chat_fn)
    if not meta_result.clean:
        print(
            f"\nMeta-commentary guardrail failed after {meta_result.attempts} attempts -- "
            "the reply still looks like conversational commentary about the "
            "writing/editing task (e.g. 'I understand, here's a revised "
            "version:') with no separable descriptive prose underneath.\n"
            "Not written. Either /accept again to retry from here, or /force "
            "to write the last reply as-is (deliberate override).\n"
        )
        return AcceptOutcome(final_reply=meta_result.last_reply, written=False)

    if meta_result.was_stripped:
        stripped_parts = []
        if meta_result.stripped_preamble:
            stripped_parts.append(
                "leading: " + " / ".join(repr(p) for p in meta_result.stripped_preamble)
            )
        if meta_result.stripped_trailing:
            stripped_parts.append(f"trailing: {meta_result.stripped_trailing!r}")
        print(
            "\nAuto-stripped conversational wrapper text found in the reply "
            f"({'; '.join(stripped_parts)}). Remaining text used instead:\n"
        )
        print(meta_result.last_reply)
        print()

    skin_result = enforce_skin_texture_guardrail(messages, meta_result.last_reply, chat_fn=chat_fn)
    if not skin_result.clean:
        violation_list = ", ".join(skin_result.violations)
        print(
            f"\nGuardrail check failed after {skin_result.attempts} attempts -- the "
            f"reply still contains disallowed skin-texture language: "
            f"{violation_list}.\n"
            "Not written. Either /accept again to retry from here, or /force "
            "to write the last reply as-is (deliberate override).\n"
        )
        return AcceptOutcome(final_reply=skin_result.last_reply, written=False)

    if skin_result.attempts > 1:
        print(
            f"\nAuto-corrected after {skin_result.attempts} attempts -- the "
            "original reply violated the natural-skin-texture "
            "guardrail. Corrected reply used instead:\n"
        )
        print(skin_result.last_reply)
        print()

    token_result = enforce_token_count_guardrail(
        messages, skin_result.last_reply, chat_fn=chat_fn, token_counter=token_counter
    )
    if not token_result.clean:
        overage = token_result.token_count - MAX_PROMPT_TOKENS
        print(
            f"\nToken-count guardrail failed after {token_result.attempts} attempts -- "
            f"the reply is still {token_result.token_count} tokens "
            f"({overage} over the {MAX_PROMPT_TOKENS}-token soft limit for "
            "prompt quality; this won't crash generation, but shorter "
            "prompts render more reliably).\n"
            "Not written. Either /accept again to retry from here, or /force "
            "to write the last reply as-is (deliberate override).\n"
        )
        return AcceptOutcome(final_reply=token_result.last_reply, written=False)

    if token_result.attempts > 1:
        print(
            f"\nAuto-trimmed after {token_result.attempts} attempts -- the "
            f"original reply exceeded the {MAX_PROMPT_TOKENS}-token soft "
            "limit. Trimmed reply used instead:\n"
        )
        print(token_result.last_reply)
        print()

    with open(config_path) as f:
        job_config = json.load(f)
    coverage_result = enforce_field_coverage_guardrail(
        job_config, messages, token_result.last_reply, chat_fn=chat_fn
    )
    if not coverage_result.clean:
        flagged_list = ", ".join(coverage_result.flagged_fields)
        print(
            f"\nField-coverage guardrail failed after {coverage_result.attempts} "
            f"attempts -- these job field(s) still don't seem to be reflected "
            f"in the reply: {flagged_list}. This is a best-effort heuristic "
            "check, not a definitive faithfulness verdict -- glance at the "
            "reply yourself before deciding.\n"
            "Not written. Either /accept again to retry from here, or /force "
            "to write the last reply as-is (deliberate override).\n"
        )
        return AcceptOutcome(final_reply=coverage_result.last_reply, written=False)

    if coverage_result.attempts > 1:
        print(
            f"\nAuto-revised after {coverage_result.attempts} attempts -- the "
            "reply appeared to be missing content from one or more job "
            "fields. Revised reply used instead:\n"
        )
        print(coverage_result.last_reply)
        print()

    write_prompt(config_path, coverage_result.last_reply)
    return AcceptOutcome(final_reply=coverage_result.last_reply, written=True)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Write ``data`` as JSON to ``path`` atomically.

    Writes to a temp file in the same directory (same filesystem, so
    ``os.replace`` is atomic) and replaces the target only after the dump
    succeeded. A crash or full disk mid-write leaves the original untouched
    and removes the temp file.
    """
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        if path.exists():
            shutil.copymode(path, tmp_name)  # mkstemp is 0600; keep the file's mode
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def write_prompt(config_path: Path, text: str) -> None:
    # No post-generation negation-pattern check (e.g. flagging "no
    # clothing"/"no watermark"-style phrasing) was added here, unlike the
    # skin-texture avoid-list's warn check above. Considered and rejected:
    # the avoid-list terms are concrete multi-word phrases with narrow,
    # identifiable meanings ("plastic skin", "poreless"), but a generic
    # "no X" / "without X" pattern is syntactically indistinguishable from
    # ordinary prose negation that has nothing to do with removal/absence
    # ("no time to waste", "no longer", "without hesitation", "no wonder")
    # -- it would fire constantly and drown the one signal a human is
    # supposed to act on. Narrowing it to a curated set of negated nouns
    # (clothing/makeup/stubble/watermark) just re-derives a second avoid-
    # list with the same false-negative problem every fixed term list in
    # this project has: a negated noun not on the list (jewelry, tattoos,
    # glasses) silently evades it forever. build_positive_framing_instruction
    # above is the mitigation instead -- a best-effort nudge, same as the
    # skin-texture instruction, with no post-hoc detector for this one.
    _warn_on_skin_texture_matches("prompt", text)
    with open(config_path) as f:
        config = json.load(f)
    config["prompt"] = text
    _atomic_write_json(config_path, config)
    print(f"\nWritten to {config_path}.")
    print(f"Run generation with:\n  ./generate.sh --config {config_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Target job config JSON file (e.g. prompt_capybara.json)",
    )
    parser.add_argument(
        "--guidelines", type=str, help="Path to a text file to seed the first message (optional)"
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Inline text to seed the first message (optional, alternative to --guidelines)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: {config_path} not found.", file=sys.stderr)
        sys.exit(1)
    with open(config_path) as f:
        job_config = json.load(f)
    character_id = job_config.get("character_id")
    if not character_id:
        print(f"Error: {config_path} has no 'character_id' field.", file=sys.stderr)
        sys.exit(1)

    system_prompt = build_system_prompt(character_id, job_config)
    messages = [{"role": "system", "content": system_prompt}]
    job_fields = _job_context_fields(job_config)

    print(f"--- Chatting with Gemma 4 (26B) about: {character_id} ({config_path}) ---")
    print(
        "Type freely to chat. Commands: /accept (or /apply, /use) to save the "
        "last reply (auto-strips conversational wrapper text/meta-commentary, "
        f"up to {MAX_META_COMMENTARY_ATTEMPTS} attempts; auto-corrects "
        f"skin-texture guardrail violations, up to {MAX_SKIN_TEXTURE_ATTEMPTS} "
        f"attempts; auto-trims if over {MAX_PROMPT_TOKENS} tokens, up to "
        f"{MAX_TOKEN_COUNT_ATTEMPTS} attempts; auto-revises if a job field "
        f"looks unaddressed, up to {MAX_FIELD_COVERAGE_ATTEMPTS} attempts), "
        "/force to write the last reply as-is bypassing all four guardrails, "
        "/quit to exit.\n"
    )

    seed_text = None
    if args.guidelines:
        seed_path = Path(args.guidelines)
        if not seed_path.exists():
            print(f"Error: {seed_path} not found.", file=sys.stderr)
            sys.exit(1)
        seed_text = seed_path.read_text().strip()
    elif args.text:
        seed_text = args.text.strip()

    last_reply: str | None = None

    while True:
        if seed_text is not None:
            user_input = seed_text
            seed_text = None
            print(f"You: {user_input}")
        else:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                print("\nDiscarded. Nothing was written.")
                return

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in QUIT_COMMANDS:
            print("Discarded. Nothing was written.")
            return

        if lowered in ACCEPT_COMMANDS:
            if last_reply is None:
                print("Nothing to accept yet -- chat with Gemma 4 first.")
                continue
            outcome = handle_accept(config_path, messages, last_reply)
            last_reply = outcome.final_reply
            if outcome.written:
                return
            # Guardrail failed and nothing was written -- stay in the loop
            # so the user can /accept again (re-runs the same check) or
            # /force (deliberate override), per handle_accept's message.
            continue

        if lowered in FORCE_COMMANDS:
            if last_reply is None:
                print("Nothing to force-write yet -- chat with Gemma 4 first.")
                continue
            write_prompt(config_path, last_reply)
            return

        messages.append({"role": "user", "content": user_input})
        reply = chat_with_rocinante(messages)
        if not reply:
            print("Error: Gemma 4 returned an empty response.", file=sys.stderr)
            continue

        messages.append({"role": "assistant", "content": reply})
        last_reply = reply
        print(f"\nGemma 4: {reply}\n")
        # Real token count, not a word-count guess, printed on every turn
        # (not just at /accept time) -- the operator sees the number
        # driving the eventual token-count guardrail before they ever hit
        # /accept, so a reply that's already well over MAX_PROMPT_TOKENS
        # isn't a surprise later.
        print(f"[{count_prompt_tokens(reply)} tokens -- soft ceiling is {MAX_PROMPT_TOKENS}]")
        # Same rationale as the token-count print above, for the same
        # reason -- surfaced on every turn, not just at /accept, so a
        # field that looks dropped isn't a surprise later. Informational
        # only here (no retry loop runs outside of handle_accept).
        _print_field_coverage(
            job_fields, find_uncovered_fields(job_fields, reply, threshold=FIELD_COVERAGE_THRESHOLD)
        )
        print()


if __name__ == "__main__":
    main()
