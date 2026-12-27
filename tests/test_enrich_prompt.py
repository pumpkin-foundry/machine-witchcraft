"""Tests for enrich_prompt.py -- Rocinante system-prompt construction and
the four /accept guardrails' wiring (meta-commentary wrapper stripping,
skin-texture avoid-list, token-count, and field-coverage -- front-loaded
hard-constraint bullets/instructions, retry-with-cap enforcement, and the
/force override)."""

import json
import logging
from pathlib import Path

import pytest

import enrich_prompt
from agent.skin_texture_lexicon import (
    SKIN_TEXTURE_AVOID_SAMPLE_TERMS,
    SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS,
)
from enrich_prompt import (
    MAX_FIELD_COVERAGE_ATTEMPTS,
    MAX_META_COMMENTARY_ATTEMPTS,
    MAX_PROMPT_TOKENS,
    MAX_SKIN_TEXTURE_ATTEMPTS,
    MAX_TOKEN_COUNT_ATTEMPTS,
    build_system_prompt,
    enforce_field_coverage_guardrail,
    enforce_meta_commentary_guardrail,
    enforce_skin_texture_guardrail,
    enforce_token_count_guardrail,
    handle_accept,
    write_prompt,
)


def test_build_system_prompt_contains_skin_texture_avoid_instruction() -> None:
    """The system prompt sent to Rocinante must actually contain the
    avoid-list instruction -- this is the real injection point this task
    is verifying, not just that some module defines the instruction.

    Only the short representative sample (SKIN_TEXTURE_AVOID_SAMPLE_TERMS)
    is asserted here, not the full SKIN_TEXTURE_AVOID_TERMS list -- the
    system prompt no longer renders the full list (see
    agent/skin_texture_lexicon.py's build_skin_texture_instruction
    docstring); the full list is still enforced post-generation via
    find_skin_texture_matches / enforce_skin_texture_guardrail, which this
    test does not exercise."""
    system_prompt = build_system_prompt("persona_1", {})
    for term in SKIN_TEXTURE_AVOID_SAMPLE_TERMS:
        assert term in system_prompt


def test_build_system_prompt_avoid_instruction_precedes_field_example() -> None:
    """Sanity check the instruction was actually spliced into the returned
    string (not just present by coincidence elsewhere) by checking its
    ordering relative to the pre-existing hard-constraints block."""
    system_prompt = build_system_prompt("persona_1", {})
    hard_constraints_idx = system_prompt.index("Hard constraints on the final prompt text")
    avoid_term_idx = system_prompt.index("over-smoothed")
    assert hard_constraints_idx < avoid_term_idx


def test_build_system_prompt_hard_constraint_bullet_present() -> None:
    """The avoid-list must now be stated as a hard-constraint bullet, not
    only in the later elaboration block -- this is the front-loaded
    guardrail language the retry-avoidance strategy depends on."""
    system_prompt = build_system_prompt("persona_1", {})
    assert "Never use airbrushed/plastic-skin language" in system_prompt


def test_build_system_prompt_pose_neutrality_hard_constraint_present() -> None:
    """The prompt text must never describe body position/limb placement/
    physical actions -- ControlNet's skeleton conditioning fully specifies
    pose, so this is a permanent, always-on hard constraint (not gated on
    any per-job flag; this codebase has no ControlNet-awareness plumbing
    into enrich_prompt.py, and pose-neutral prompts are simply the
    project's standing default)."""
    system_prompt = build_system_prompt("persona_1", {})
    assert "Never describe body position, limb placement, or specific" in system_prompt
    assert "one hand on her hip" in system_prompt


def test_build_system_prompt_hand_bullet_no_longer_examples_a_position() -> None:
    """Regression guard: the neighboring hand-simplicity bullet used to
    give 'one hand resting on her hip' as its own example of an ALLOWED
    phrasing -- directly contradicting the pose-neutrality bullet's ban on
    that exact phrase. That example must be gone now that hand position is
    also covered by the pose-neutral constraint."""
    system_prompt = build_system_prompt("persona_1", {})
    assert "one hand resting on her hip" not in system_prompt


def test_build_system_prompt_hard_constraint_bullet_precedes_elaboration() -> None:
    """The hard-constraint bullet must appear inside the hard-constraints
    list itself, before the later full-term-list elaboration block --
    otherwise it's just a fifth restatement in the wrong place, not a
    front-loaded guardrail."""
    system_prompt = build_system_prompt("persona_1", {})
    hard_constraints_idx = system_prompt.index("Hard constraints on the final prompt text")
    bullet_idx = system_prompt.index("Never use airbrushed/plastic-skin language")
    avoid_list_idx = system_prompt.index("over-smoothed")
    assert hard_constraints_idx < bullet_idx < avoid_list_idx


def test_build_system_prompt_contains_skin_texture_emphasis_instruction() -> None:
    """The emphasis-list instruction (positive counterpart to the avoid-list)
    must actually reach the constructed system prompt, same injection point
    as the avoid-list instruction.

    Only the short representative sample (SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS)
    is asserted here, not the full 14-term SKIN_TEXTURE_EMPHASIS_TERMS list
    -- see build_skin_texture_emphasis_instruction's docstring."""
    system_prompt = build_system_prompt("persona_1", {})
    for term in SKIN_TEXTURE_EMPHASIS_SAMPLE_TERMS:
        assert term in system_prompt


def test_build_system_prompt_contains_positive_framing_instruction() -> None:
    """The general prefer-affirmative-over-negated-phrasing instruction
    must actually reach the constructed system prompt."""
    system_prompt = build_system_prompt("persona_1", {})
    assert "topless" in system_prompt
    assert "no clothing" in system_prompt


def test_build_system_prompt_avoid_instruction_precedes_emphasis_and_framing() -> None:
    """Sanity-check the three instructions were spliced in after the hard
    constraints block, in the documented order (avoid -> emphasis ->
    positive-framing -> job context), not just present somewhere."""
    system_prompt = build_system_prompt("persona_1", {})
    hard_constraints_idx = system_prompt.index("Hard constraints on the final prompt text")
    avoid_idx = system_prompt.index("over-smoothed")
    # "authentic unretouched texture" is used (not "natural skin pores") because
    # it is unique to the emphasis list: the tracked persona_1 style_register
    # is neutral (tests are isolated from the local overlay by conftest), and
    # a phrase that can also appear in a character's style_register would
    # appear earlier in the prompt and give a false failure.
    emphasis_idx = system_prompt.index("authentic unretouched texture")
    framing_idx = system_prompt.index("topless")
    job_fields_idx = system_prompt.index("This job's other fields are already fixed")
    assert hard_constraints_idx < avoid_idx < emphasis_idx < framing_idx < job_fields_idx


def _make_job_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "job.json"
    config_path.write_text(json.dumps({"character_id": "persona_1"}))
    return config_path


def _make_job_config_with_fields(tmp_path: Path, **fields: str) -> Path:
    config_path = tmp_path / "job.json"
    config_path.write_text(json.dumps({"character_id": "persona_1", **fields}))
    return config_path


def test_write_prompt_logs_warning_on_skin_texture_match(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config_path = _make_job_config(tmp_path)
    with caplog.at_level(logging.WARNING):
        write_prompt(config_path, "she stands still, flawless skin glowing under the lamp")
    assert any("flawless skin" in record.getMessage() for record in caplog.records)
    assert any("prompt" in record.getMessage() for record in caplog.records)


def test_write_prompt_does_not_warn_on_clean_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config_path = _make_job_config(tmp_path)
    with caplog.at_level(logging.WARNING):
        write_prompt(config_path, "she stands still, visible skin pores under the lamp")
    assert caplog.records == []


def test_write_prompt_still_writes_text_despite_warning(tmp_path: Path) -> None:
    """write_prompt() itself remains unconditional -- it's what /force
    calls directly, bypassing enforce_skin_texture_guardrail entirely."""
    config_path = _make_job_config(tmp_path)
    write_prompt(config_path, "airbrushed and glossy skin under studio light")
    written = json.loads(config_path.read_text())
    assert written["prompt"] == "airbrushed and glossy skin under studio light"


def test_force_writes_violating_text_unconditionally(tmp_path: Path) -> None:
    """/force's code path in main() is exactly write_prompt(config_path,
    last_reply) with no guardrail check in front of it -- this asserts
    that contract directly: a violating reply is written as-is, no
    enforcement, no retry."""
    config_path = _make_job_config(tmp_path)
    write_prompt(config_path, "poreless and doll-like skin, deliberately overridden")
    written = json.loads(config_path.read_text())
    assert written["prompt"] == "poreless and doll-like skin, deliberately overridden"


def test_enforce_skin_texture_guardrail_clean_on_first_attempt() -> None:
    """A clean reply needs no retry -- chat_fn must never be called."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def unexpected_call(_: list[dict[str, str]]) -> str:
        raise AssertionError("chat_fn should not be called for a clean first reply")

    result = enforce_skin_texture_guardrail(
        messages, "visible skin pores under the lamp", chat_fn=unexpected_call
    )
    assert result.clean
    assert result.attempts == 1
    assert result.last_reply == "visible skin pores under the lamp"
    assert result.violations == []
    # No corrective turns should have been appended.
    assert messages == [{"role": "system", "content": "sys"}]


def test_enforce_skin_texture_guardrail_retries_once_and_succeeds() -> None:
    """A violating first reply gets one corrective retry; the clean reply
    from that retry is what gets returned as last_reply."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    calls: list[list[dict[str, str]]] = []

    def fake_chat(msgs: list[dict[str, str]]) -> str:
        calls.append(list(msgs))
        return "visible skin pores under the lamp"

    result = enforce_skin_texture_guardrail(
        messages, "flawless skin under the lamp", chat_fn=fake_chat
    )
    assert result.clean
    assert result.attempts == 2
    assert result.last_reply == "visible skin pores under the lamp"
    assert len(calls) == 1
    # A corrective user turn naming the violation, and the clean assistant
    # reply, must both have been appended to the shared conversation.
    assert messages[-2] == {
        "role": "user",
        "content": (
            "Your last reply used the phrase(s) 'flawless skin', which aren't "
            "allowed (they contradict the natural-skin-texture requirement). "
            "Please rewrite keeping everything else the same, without using "
            "that phrase or anything equivalent."
        ),
    }
    assert messages[-1] == {"role": "assistant", "content": "visible skin pores under the lamp"}


def test_enforce_skin_texture_guardrail_exhausts_cap_without_writing() -> None:
    """After MAX_SKIN_TEXTURE_ATTEMPTS total replies all violate, the loop
    must stop (not retry forever) and report the failure via the returned
    GuardrailResult rather than raising or writing anything."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    call_count = 0

    def always_violating(msgs: list[dict[str, str]]) -> str:
        nonlocal call_count
        call_count += 1
        return "flawless skin, still bad"

    result = enforce_skin_texture_guardrail(
        messages, "flawless skin, first try", chat_fn=always_violating
    )
    assert not result.clean
    assert result.attempts == MAX_SKIN_TEXTURE_ATTEMPTS
    assert "flawless skin" in result.violations
    assert result.last_reply == "flawless skin, still bad"
    # attempt 1 is the reply passed in (no call); attempts 2..cap are
    # retries, so call_count == cap - 1.
    assert call_count == MAX_SKIN_TEXTURE_ATTEMPTS - 1


def test_handle_accept_writes_clean_reply_immediately(tmp_path: Path) -> None:
    config_path = _make_job_config(tmp_path)
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def unexpected_call(_: list[dict[str, str]]) -> str:
        raise AssertionError("chat_fn should not be called for a clean reply")

    outcome = handle_accept(
        config_path,
        messages,
        "visible skin pores under the lamp",
        chat_fn=unexpected_call,
        token_counter=lambda _: 10,
    )
    assert outcome.written
    assert outcome.final_reply == "visible skin pores under the lamp"
    written = json.loads(config_path.read_text())
    assert written["prompt"] == "visible skin pores under the lamp"


def test_handle_accept_auto_corrects_then_writes_clean_retry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _make_job_config(tmp_path)
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    outcome = handle_accept(
        config_path,
        messages,
        "flawless skin under the lamp",
        chat_fn=lambda msgs: "visible skin pores under the lamp",
        token_counter=lambda _: 10,
    )
    assert outcome.written
    assert outcome.final_reply == "visible skin pores under the lamp"
    written = json.loads(config_path.read_text())
    assert written["prompt"] == "visible skin pores under the lamp"
    captured = capsys.readouterr()
    assert "Auto-corrected" in captured.out
    assert "visible skin pores under the lamp" in captured.out


def test_handle_accept_exhausts_cap_does_not_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _make_job_config(tmp_path)
    original = json.loads(config_path.read_text())
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    outcome = handle_accept(
        config_path,
        messages,
        "flawless skin, always",
        chat_fn=lambda msgs: "flawless skin, still",
        token_counter=lambda _: 10,
    )
    assert not outcome.written
    assert outcome.final_reply == "flawless skin, still"
    assert json.loads(config_path.read_text()) == original
    captured = capsys.readouterr()
    assert "Guardrail check failed" in captured.out
    assert "flawless skin" in captured.out
    assert "/force" in captured.out


def test_enforce_token_count_guardrail_clean_on_first_attempt() -> None:
    """A reply already at/under the limit needs no retry -- chat_fn must
    never be called."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def unexpected_call(_: list[dict[str, str]]) -> str:
        raise AssertionError("chat_fn should not be called for a clean first reply")

    result = enforce_token_count_guardrail(
        messages, "a short reply", chat_fn=unexpected_call, token_counter=lambda _: 100
    )
    assert result.clean
    assert result.attempts == 1
    assert result.last_reply == "a short reply"
    assert result.token_count == 100
    # No corrective turns should have been appended.
    assert messages == [{"role": "system", "content": "sys"}]


def test_enforce_token_count_guardrail_at_exact_limit_is_clean() -> None:
    """MAX_PROMPT_TOKENS itself is not an overage -- the check is a strict
    `>`, not `>=`."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    result = enforce_token_count_guardrail(
        messages,
        "right at the limit",
        chat_fn=lambda _: "unused",
        token_counter=lambda _: MAX_PROMPT_TOKENS,
    )
    assert result.clean
    assert result.token_count == MAX_PROMPT_TOKENS


def test_enforce_token_count_guardrail_retries_once_and_succeeds() -> None:
    """An over-limit first reply gets one corrective retry; the trimmed
    reply from that retry is what gets returned as last_reply."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    calls: list[list[dict[str, str]]] = []
    counts = iter([549, 480])

    def fake_chat(msgs: list[dict[str, str]]) -> str:
        calls.append(list(msgs))
        return "trimmed reply"

    result = enforce_token_count_guardrail(
        messages, "long reply", chat_fn=fake_chat, token_counter=lambda _: next(counts)
    )
    assert result.clean
    assert result.attempts == 2
    assert result.last_reply == "trimmed reply"
    assert result.token_count == 480
    assert len(calls) == 1
    # A corrective user turn naming the exact overage, and the trimmed
    # assistant reply, must both have been appended to the shared
    # conversation.
    assert messages[-2] == {
        "role": "user",
        "content": (
            "Your last reply is 549 tokens, 37 over the 512-token soft "
            "limit for prompt quality (this won't break anything "
            "technically, but shorter prompts render more reliably). "
            "Please trim it by roughly that much -- tighten the prose, "
            "don't cut content wholesale -- keeping everything else about "
            "it the same."
        ),
    }
    assert messages[-1] == {"role": "assistant", "content": "trimmed reply"}


def test_enforce_token_count_guardrail_exhausts_cap_without_writing() -> None:
    """After MAX_TOKEN_COUNT_ATTEMPTS total replies are all over the
    limit, the loop must stop (not retry forever) and report the failure
    via the returned TokenCountGuardrailResult rather than raising or
    writing anything."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    call_count = 0

    def always_long(msgs: list[dict[str, str]]) -> str:
        nonlocal call_count
        call_count += 1
        return "still long"

    result = enforce_token_count_guardrail(
        messages, "long reply", chat_fn=always_long, token_counter=lambda _: 600
    )
    assert not result.clean
    assert result.attempts == MAX_TOKEN_COUNT_ATTEMPTS
    assert result.token_count == 600
    assert result.last_reply == "still long"
    # attempt 1 is the reply passed in (no call); attempts 2..cap are
    # retries, so call_count == cap - 1.
    assert call_count == MAX_TOKEN_COUNT_ATTEMPTS - 1


def test_enforce_token_count_guardrail_prints_token_count_each_attempt(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real token count must be printed for the operator on every
    attempt, not just reported in the returned result -- this is what
    satisfies 'return token count' without trusting Rocinante to
    self-report one."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    counts = iter([549, 480])
    enforce_token_count_guardrail(
        messages,
        "long reply",
        chat_fn=lambda _: "trimmed reply",
        token_counter=lambda _: next(counts),
    )
    captured = capsys.readouterr()
    assert "549 tokens" in captured.out
    assert "480 tokens" in captured.out


def test_handle_accept_auto_trims_then_writes_clean_retry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Composition check: a skin-texture-clean reply that's over the
    token limit gets trimmed via the token-count guardrail and then
    written, without ever touching the skin-texture retry path."""
    config_path = _make_job_config(tmp_path)
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    counts = iter([549, 480])

    outcome = handle_accept(
        config_path,
        messages,
        "visible skin pores under the lamp, a very long reply",
        chat_fn=lambda msgs: "visible skin pores under the lamp, trimmed",
        token_counter=lambda _: next(counts),
    )
    assert outcome.written
    assert outcome.final_reply == "visible skin pores under the lamp, trimmed"
    written = json.loads(config_path.read_text())
    assert written["prompt"] == "visible skin pores under the lamp, trimmed"
    captured = capsys.readouterr()
    assert "Auto-trimmed" in captured.out
    assert "Auto-corrected" not in captured.out


def test_handle_accept_token_count_exhausts_cap_does_not_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _make_job_config(tmp_path)
    original = json.loads(config_path.read_text())
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    outcome = handle_accept(
        config_path,
        messages,
        "visible skin pores under the lamp, always too long",
        chat_fn=lambda msgs: "visible skin pores under the lamp, still too long",
        token_counter=lambda _: 600,
    )
    assert not outcome.written
    assert outcome.final_reply == "visible skin pores under the lamp, still too long"
    assert json.loads(config_path.read_text()) == original
    captured = capsys.readouterr()
    assert "Token-count guardrail failed" in captured.out
    assert "600 tokens" in captured.out
    assert "88 over" in captured.out
    assert "/force" in captured.out


def test_handle_accept_skin_texture_checked_before_token_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reply that violates both guardrails must fail on skin-texture
    first -- the token-count guardrail should never even run, per the
    documented ordering in handle_accept."""
    config_path = _make_job_config(tmp_path)
    original = json.loads(config_path.read_text())
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def unexpected_token_counter(_: str) -> int:
        raise AssertionError("token_counter should not run before skin-texture guardrail resolves")

    outcome = handle_accept(
        config_path,
        messages,
        "flawless skin, always",
        chat_fn=lambda msgs: "flawless skin, still",
        token_counter=unexpected_token_counter,
    )
    assert not outcome.written
    assert json.loads(config_path.read_text()) == original
    captured = capsys.readouterr()
    assert "disallowed skin-texture language" in captured.out


def test_enforce_field_coverage_guardrail_clean_on_first_attempt() -> None:
    """A reply covering every non-empty job field needs no retry --
    chat_fn must never be called."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    job_config = {"character_id": "persona_1", "outfit": "traditional saree"}

    def unexpected_call(_: list[dict[str, str]]) -> str:
        raise AssertionError("chat_fn should not be called for a clean first reply")

    result = enforce_field_coverage_guardrail(
        job_config,
        messages,
        "she stands wrapped in a traditional saree",
        chat_fn=unexpected_call,
    )
    assert result.clean
    assert result.attempts == 1
    assert result.flagged_fields == []
    assert messages == [{"role": "system", "content": "sys"}]


def test_enforce_field_coverage_guardrail_no_fields_is_trivially_clean() -> None:
    """A job config with none of JOB_CONTEXT_FIELDS set has nothing to
    check -- always clean, first attempt, no chat_fn call."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    job_config = {"character_id": "persona_1"}

    def unexpected_call(_: list[dict[str, str]]) -> str:
        raise AssertionError("chat_fn should not be called when there are no fields to check")

    result = enforce_field_coverage_guardrail(
        job_config, messages, "literally anything", chat_fn=unexpected_call
    )
    assert result.clean
    assert result.attempts == 1


def test_enforce_field_coverage_guardrail_retries_once_and_succeeds() -> None:
    """A reply dropping a job field gets one corrective retry naming that
    field; the covering reply from that retry is what gets returned."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    job_config = {"character_id": "persona_1", "outfit": "traditional saree"}
    calls: list[list[dict[str, str]]] = []

    def fake_chat(msgs: list[dict[str, str]]) -> str:
        calls.append(list(msgs))
        return "she stands wrapped in a traditional saree, candlelight around her"

    result = enforce_field_coverage_guardrail(
        job_config,
        messages,
        "she stands nude in an empty white room",
        chat_fn=fake_chat,
    )
    assert result.clean
    assert result.attempts == 2
    assert "traditional saree" in result.last_reply
    assert len(calls) == 1
    assert messages[-2]["role"] == "user"
    assert "outfit" in messages[-2]["content"]
    assert "traditional saree" in messages[-2]["content"]
    assert messages[-1] == {
        "role": "assistant",
        "content": "she stands wrapped in a traditional saree, candlelight around her",
    }


def test_enforce_field_coverage_guardrail_exhausts_cap_without_writing() -> None:
    """After MAX_FIELD_COVERAGE_ATTEMPTS total replies all still flag the
    same field, the loop must stop (not retry forever) and report the
    failure via the returned result rather than raising."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    job_config = {"character_id": "persona_1", "outfit": "traditional saree"}
    call_count = 0

    def always_missing(msgs: list[dict[str, str]]) -> str:
        nonlocal call_count
        call_count += 1
        return "she stands nude in an empty white room, still"

    result = enforce_field_coverage_guardrail(
        job_config,
        messages,
        "she stands nude in an empty white room",
        chat_fn=always_missing,
    )
    assert not result.clean
    assert result.attempts == MAX_FIELD_COVERAGE_ATTEMPTS
    assert result.flagged_fields == ["outfit"]
    assert call_count == MAX_FIELD_COVERAGE_ATTEMPTS - 1


def test_enforce_field_coverage_guardrail_prints_per_field_verdict(
    capsys: pytest.CaptureFixture[str],
) -> None:
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    job_config = {
        "character_id": "persona_1",
        "outfit": "traditional saree",
        "mood": "somber candlelight",
    }
    enforce_field_coverage_guardrail(
        job_config,
        messages,
        "she wears a traditional saree, somber candlelight around her",
        chat_fn=lambda _: "unused",
    )
    captured = capsys.readouterr()
    assert "outfit OK" in captured.out
    assert "mood OK" in captured.out


def test_handle_accept_field_coverage_checked_last(tmp_path: Path) -> None:
    """A reply that's clean on skin-texture and token-count but drops a
    job field must still be caught and revised by the field-coverage
    guardrail before writing."""
    config_path = _make_job_config_with_fields(tmp_path, outfit="traditional saree")
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    outcome = handle_accept(
        config_path,
        messages,
        "she stands nude in an empty white room",
        chat_fn=lambda msgs: "she stands wrapped in a traditional saree",
        token_counter=lambda _: 10,
    )
    assert outcome.written
    assert "traditional saree" in outcome.final_reply
    written = json.loads(config_path.read_text())
    assert written["prompt"] == "she stands wrapped in a traditional saree"


def test_handle_accept_field_coverage_exhausts_cap_does_not_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _make_job_config_with_fields(tmp_path, outfit="traditional saree")
    original = json.loads(config_path.read_text())
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    outcome = handle_accept(
        config_path,
        messages,
        "she stands nude in an empty white room",
        chat_fn=lambda msgs: "she stands nude in an empty white room, still",
        token_counter=lambda _: 10,
    )
    assert not outcome.written
    assert json.loads(config_path.read_text()) == original
    captured = capsys.readouterr()
    assert "Field-coverage guardrail failed" in captured.out
    assert "outfit" in captured.out
    assert "/force" in captured.out


def test_handle_accept_field_coverage_runs_after_skin_texture_and_token_count(
    tmp_path: Path,
) -> None:
    """Composition check: field-coverage must run on the settled output of
    the other two guardrails, not the raw first reply -- verified here by
    having the skin-texture retry be the one that actually introduces the
    field content, and confirming the write reflects that final text."""
    config_path = _make_job_config_with_fields(tmp_path, outfit="traditional saree")
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    replies = iter(
        [
            # Response to the skin-texture corrective retry: clean skin
            # language AND now also mentions the outfit field.
            "she stands wrapped in a traditional saree, visible skin pores under the lamp",
        ]
    )

    outcome = handle_accept(
        config_path,
        messages,
        "flawless skin, nothing else on",
        chat_fn=lambda msgs: next(replies),
        token_counter=lambda _: 10,
    )
    assert outcome.written
    written = json.loads(config_path.read_text())
    assert written["prompt"] == (
        "she stands wrapped in a traditional saree, visible skin pores under the lamp"
    )


def test_enforce_meta_commentary_guardrail_clean_on_first_attempt() -> None:
    """A reply with no wrapper text needs no retry -- chat_fn must never
    be called."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def unexpected_call(_: list[dict[str, str]]) -> str:
        raise AssertionError("chat_fn should not be called for a clean first reply")

    result = enforce_meta_commentary_guardrail(
        messages, "she stands wrapped in a traditional saree", chat_fn=unexpected_call
    )
    assert result.clean
    assert result.attempts == 1
    assert result.last_reply == "she stands wrapped in a traditional saree"
    assert not result.was_stripped
    assert messages == [{"role": "system", "content": "sys"}]


def test_enforce_meta_commentary_guardrail_strips_wrapper_without_calling_chat_fn() -> None:
    """The preferred resolution path is programmatic stripping, not a
    network round trip -- a reply with a separable wrapper must resolve
    on attempt 1 with chat_fn never called."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    def unexpected_call(_: list[dict[str, str]]) -> str:
        raise AssertionError("chat_fn should not be called when stripping alone resolves it")

    reply = (
        "I understand -- here's a revised version:\n\n"
        "she stands wrapped in a traditional saree, candlelight around her"
    )
    result = enforce_meta_commentary_guardrail(messages, reply, chat_fn=unexpected_call)
    assert result.clean
    assert result.attempts == 1
    assert result.last_reply == "she stands wrapped in a traditional saree, candlelight around her"
    assert result.was_stripped
    assert result.stripped_preamble == ["I understand -- here's a revised version:"]
    assert result.stripped_trailing is None
    # Stripping doesn't need a new conversation turn.
    assert messages == [{"role": "system", "content": "sys"}]


def test_enforce_meta_commentary_guardrail_strips_trailing_wrapper() -> None:
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    trailing = (
        "I pulled the outfit details into the description alongside her skin characteristics."
    )
    reply = "she stands wrapped in a traditional saree, candlelight around her\n\n" + trailing
    result = enforce_meta_commentary_guardrail(
        messages, reply, chat_fn=lambda _: (_ for _ in ()).throw(AssertionError("unexpected call"))
    )
    assert result.clean
    assert result.attempts == 1
    assert result.last_reply == "she stands wrapped in a traditional saree, candlelight around her"
    assert result.stripped_trailing == trailing


def test_enforce_meta_commentary_guardrail_falls_back_to_retry_when_reply_is_all_wrapper() -> None:
    """When the whole reply looks like wrapper text with nothing
    separable underneath, stripping can't safely resolve it -- a
    corrective retry must run, and a reply with real content on retry
    must be accepted."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    calls: list[list[dict[str, str]]] = []

    def fake_chat(msgs: list[dict[str, str]]) -> str:
        calls.append(list(msgs))
        return "she stands wrapped in a traditional saree, candlelight around her"

    reply = (
        "I understand -- here's a revised version:\n\n"
        "I pulled the outfit details into the description and kept everything else the same."
    )
    result = enforce_meta_commentary_guardrail(messages, reply, chat_fn=fake_chat)
    assert result.clean
    assert result.attempts == 2
    assert result.last_reply == "she stands wrapped in a traditional saree, candlelight around her"
    assert len(calls) == 1
    assert messages[-2]["role"] == "user"
    assert "ONLY the descriptive paragraph" in messages[-2]["content"]
    assert messages[-1] == {
        "role": "assistant",
        "content": "she stands wrapped in a traditional saree, candlelight around her",
    }


def test_enforce_meta_commentary_guardrail_exhausts_cap_without_writing() -> None:
    """After MAX_META_COMMENTARY_ATTEMPTS total replies are all
    entirely-wrapper with nothing recoverable, the loop must stop (not
    retry forever) and report failure via the returned result rather than
    raising or writing anything."""
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    call_count = 0
    always_wrapper = (
        "I understand -- here's a revised version:\n\n"
        "I pulled the outfit details into the description and kept everything else the same."
    )

    def always_wrapper_chat(msgs: list[dict[str, str]]) -> str:
        nonlocal call_count
        call_count += 1
        return always_wrapper

    result = enforce_meta_commentary_guardrail(
        messages, always_wrapper, chat_fn=always_wrapper_chat
    )
    assert not result.clean
    assert result.attempts == MAX_META_COMMENTARY_ATTEMPTS
    assert result.last_reply == always_wrapper
    assert call_count == MAX_META_COMMENTARY_ATTEMPTS - 1


def test_handle_accept_strips_meta_commentary_then_writes_clean_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _make_job_config(tmp_path)
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]

    reply = (
        "I understand -- here's a revised version:\n\n"
        "she stands wrapped in a traditional saree, visible skin pores under the lamp"
    )
    outcome = handle_accept(
        config_path,
        messages,
        reply,
        chat_fn=lambda _: (_ for _ in ()).throw(AssertionError("unexpected chat_fn call")),
        token_counter=lambda _: 10,
    )
    assert outcome.written
    assert outcome.final_reply == (
        "she stands wrapped in a traditional saree, visible skin pores under the lamp"
    )
    written = json.loads(config_path.read_text())
    assert written["prompt"] == (
        "she stands wrapped in a traditional saree, visible skin pores under the lamp"
    )
    captured = capsys.readouterr()
    assert "Auto-stripped conversational wrapper text" in captured.out


def test_handle_accept_meta_commentary_exhausts_cap_does_not_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _make_job_config(tmp_path)
    original = json.loads(config_path.read_text())
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    always_wrapper = (
        "I understand -- here's a revised version:\n\n"
        "I pulled the outfit details into the description and kept everything else the same."
    )

    outcome = handle_accept(
        config_path,
        messages,
        always_wrapper,
        chat_fn=lambda _: always_wrapper,
        token_counter=lambda _: 10,
    )
    assert not outcome.written
    assert json.loads(config_path.read_text()) == original
    captured = capsys.readouterr()
    assert "Meta-commentary guardrail failed" in captured.out
    assert "/force" in captured.out


def test_handle_accept_meta_commentary_checked_before_skin_texture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reply that's entirely unrecoverable wrapper text must fail on
    meta-commentary first -- the skin-texture guardrail's own reporting
    must never appear, since it never gets a settled reply to check."""
    config_path = _make_job_config(tmp_path)
    messages: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
    always_wrapper = (
        "I understand -- here's a revised version:\n\n"
        "I pulled the outfit details into the description and kept everything else the same."
    )

    outcome = handle_accept(
        config_path,
        messages,
        always_wrapper,
        chat_fn=lambda _: always_wrapper,
        token_counter=lambda _: (_ for _ in ()).throw(
            AssertionError("token_counter should not run before meta-commentary resolves")
        ),
    )
    assert not outcome.written
    captured = capsys.readouterr()
    assert "Meta-commentary guardrail failed" in captured.out
    assert "disallowed skin-texture language" not in captured.out


def test_write_prompt_failing_dump_leaves_original_file_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_prompt is atomic: a crash mid-write must not truncate the job config."""
    config_path = tmp_path / "job.json"
    original = json.dumps({"character_id": "persona_1", "prompt": "old"}, indent=2) + "\n"
    config_path.write_text(original)

    def exploding_dump(obj: object, fp: object, **kwargs: object) -> None:
        fp.write("{partial")  # type: ignore[attr-defined]
        raise OSError("disk full")

    monkeypatch.setattr(enrich_prompt.json, "dump", exploding_dump)

    with pytest.raises(OSError, match="disk full"):
        write_prompt(config_path, "a brand new prompt")

    assert config_path.read_text() == original
    assert [p.name for p in tmp_path.iterdir()] == ["job.json"]  # no temp file left behind


def test_write_prompt_replaces_the_prompt_and_keeps_other_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "job.json"
    config_path.write_text(json.dumps({"character_id": "persona_1", "seed": 7}))

    write_prompt(config_path, "new text")

    saved = json.loads(config_path.read_text())
    assert saved == {"character_id": "persona_1", "seed": 7, "prompt": "new text"}
    assert [p.name for p in tmp_path.iterdir()] == ["job.json"]
