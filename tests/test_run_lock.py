"""H1-D: a per-run flock stops two processes from running (and double-submitting) one run."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agent.recipe import DEFAULT_LORA_CATALOG_PATH, load_lora_catalog
from agent.runner import RunLockedError, StageOutcomeUnknownError, run_recipe
from tests.recipe_helpers import seed_run_json
from tests.test_runner import TEMPLATE_PATH, FakeComfyRunnerClient, _h6_recipe


class SlowClient(FakeComfyRunnerClient):
    async def wait(self, prompt_id: str) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return await super().wait(prompt_id)


def _call(tmp_path: Path, client: FakeComfyRunnerClient, **kw: Any) -> Any:
    return run_recipe(
        _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=tmp_path,
        seed=1,
        run_id="same-run",
        **kw,
    )


@pytest.mark.parametrize("resume", [False, True])
async def test_second_concurrent_runner_is_refused_and_only_one_set_of_submits(
    tmp_path: Path, resume: bool
) -> None:
    if resume:
        seed_run_json(tmp_path, "same-run", _h6_recipe())
    c1, c2 = SlowClient(), SlowClient()
    results = await asyncio.gather(
        _call(tmp_path, c1, resume=resume),
        _call(tmp_path, c2, resume=resume),
        return_exceptions=True,
    )
    errors = [r for r in results if isinstance(r, BaseException)]
    assert len(errors) == 1
    assert isinstance(errors[0], RunLockedError)
    assert "same-run" in str(errors[0])
    assert len(c1.submitted) + len(c2.submitted) == 2


async def test_lock_is_released_after_success_and_after_failure(tmp_path: Path) -> None:
    c = FakeComfyRunnerClient()
    c.submit_error = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        await _call(tmp_path, c)
    # Lock freed on the exception path: the resume gets PAST the lock (and is then refused for
    # the right reason: the stage was left 'submitting', so the outcome is unknown).
    with pytest.raises(StageOutcomeUnknownError):
        await _call(tmp_path, FakeComfyRunnerClient(), resume=True)

    await _call(tmp_path / "other", FakeComfyRunnerClient())
    await _call(tmp_path / "other", FakeComfyRunnerClient(), resume=True)  # free after success


async def test_lock_is_released_on_keyboard_interrupt(tmp_path: Path) -> None:
    c = FakeComfyRunnerClient()
    c.submit_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        await _call(tmp_path, c)
    with pytest.raises(StageOutcomeUnknownError):
        await _call(tmp_path, FakeComfyRunnerClient(), resume=True)
