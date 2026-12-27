"""M2-D: StageOutcomeUnknownError must not be a dead end."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import render_cli
from agent.comfy import (
    ComfyUIClient,
    ComfyUIExecutionDetails,
    ComfyUIExecutionError,
    ComfyUIInterruptedError,
    ComfyUISubmitNotSentError,
    ComfyUISubmitOutcomeUnknownError,
)
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, load_lora_catalog
from agent.runner import StageOutcomeUnknownError, StageStateFile, run_recipe
from tests.recipe_helpers import seed_run_json
from tests.test_runner import TEMPLATE_PATH, FakeComfyRunnerClient, _h6_recipe


def _call(root: Path, client: FakeComfyRunnerClient, run_id: str = "r1", **kw: Any) -> Any:
    return run_recipe(
        _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=root,
        seed=1,
        run_id=run_id,
        **kw,
    )


def _seed(root: Path, state: str, **kw: Any) -> None:
    seed_run_json(root, "r1", _h6_recipe())
    base: dict[str, Any] = {
        "stage_index": 0,
        "stage_name": "pose_lock",
        "state": state,
        "filename_prefix": "mw/s-r1_0_1_deadbeef",
        "updated_at": "2026-12-14T10:00:00Z",
    }
    base.update(kw)
    (root / "runs" / "r1" / "0_pose_lock.stage.json").write_text(
        json.dumps(StageStateFile(**base).model_dump(mode="json")), encoding="utf-8"
    )


def _stage0_state(root: Path) -> StageStateFile:
    return StageStateFile.model_validate_json(
        (root / "runs" / "r1" / "0_pose_lock.stage.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "exc",
    [
        ComfyUIExecutionError(ComfyUIExecutionDetails(node_id="3")),
        ComfyUIInterruptedError(ComfyUIExecutionDetails(node_id="3")),
    ],
)
async def test_execution_failure_seen_on_resume_is_a_known_failure_and_retries_as_attempt_2(
    tmp_path: Path, exc: Exception
) -> None:
    _seed(tmp_path, "submitted", prompt_id="old")
    client = FakeComfyRunnerClient()
    client.wait_errors["old"] = exc
    manifest = await _call(tmp_path, client, resume=True)
    assert manifest.status == "completed"
    assert client.submitted[0]["9"]["inputs"]["filename_prefix"].startswith("mw/s-r1_0_2_")
    assert _stage0_state(tmp_path).attempt == 2


async def test_connect_error_on_post_is_not_sent_and_resume_retries_without_unknown(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    client.submit_error = ComfyUISubmitNotSentError("connect refused: request never sent")
    with pytest.raises(ComfyUISubmitNotSentError):
        await _call(tmp_path, client)
    assert _stage0_state(tmp_path).state == "failed"
    retry = FakeComfyRunnerClient()
    await _call(tmp_path, retry, resume=True)
    assert retry.submitted[0]["9"]["inputs"]["filename_prefix"].startswith("mw/s-r1_0_2_")


async def test_other_transport_errors_stay_outcome_unknown(tmp_path: Path) -> None:
    client = FakeComfyRunnerClient()
    client.submit_unknown_once = True
    with pytest.raises(ComfyUISubmitOutcomeUnknownError):
        await _call(tmp_path, client)
    assert _stage0_state(tmp_path).state == "submitting"


async def test_comfy_client_maps_connect_errors_to_not_sent_and_read_timeouts_to_unknown() -> None:
    def make(exc: Exception) -> ComfyUIClient:
        def handler(request: httpx.Request) -> httpx.Response:
            raise exc

        return ComfyUIClient(base_url="http://fake", transport=httpx.MockTransport(handler))

    req = httpx.Request("POST", "http://fake/prompt")
    for exc in (httpx.ConnectError("x", request=req), httpx.ConnectTimeout("x", request=req)):
        c = make(exc)
        try:
            with pytest.raises(ComfyUISubmitNotSentError):
                await c.submit({"1": {}})
        finally:
            await c.aclose()
    c = make(httpx.ReadTimeout("x", request=req))
    try:
        with pytest.raises(ComfyUISubmitOutcomeUnknownError) as info:
            await c.submit({"1": {}})
        assert not isinstance(info.value, ComfyUISubmitNotSentError)
    finally:
        await c.aclose()


async def test_abandon_unknown_stage_with_no_trace_marks_failed_and_retries(
    tmp_path: Path,
) -> None:
    _seed(tmp_path, "submitting", client_id="cid")
    with pytest.raises(StageOutcomeUnknownError):
        await _call(tmp_path, FakeComfyRunnerClient(), resume=True)
    client = FakeComfyRunnerClient()
    manifest = await _call(tmp_path, client, resume=True, abandon_unknown_stage=True)
    assert manifest.status == "completed"
    assert client.submitted[0]["9"]["inputs"]["filename_prefix"].startswith("mw/s-r1_0_2_")


async def test_abandon_unknown_stage_still_adopts_a_trace_if_one_exists(tmp_path: Path) -> None:
    _seed(tmp_path, "submitting", client_id="cid")
    client = FakeComfyRunnerClient()
    client.queued["pid_x"] = "mw/s-r1_0_1_deadbeef"  # still running on the pod
    await _call(tmp_path, client, resume=True, abandon_unknown_stage=True)
    assert all(
        not w["9"]["inputs"]["filename_prefix"].startswith("mw/s-r1_0_2_") for w in client.submitted
    )


async def test_unknown_message_says_exactly_what_to_do(tmp_path: Path) -> None:
    _seed(tmp_path, "submitting", client_id="cid")
    with pytest.raises(StageOutcomeUnknownError) as info:
        await _call(tmp_path, FakeComfyRunnerClient(), resume=True)
    msg = str(info.value)
    assert "/queue" in msg
    assert "--resume" in msg
    assert "--abandon-unknown-stage" in msg
    assert "mw/s-r1_0_1_deadbeef" in msg


def test_cli_abandon_requires_resume_and_run_id(tmp_path: Path) -> None:
    for argv in (
        ["--recipe", "r.json", "--abandon-unknown-stage"],
        ["--recipe", "r.json", "--abandon-unknown-stage", "--resume"],
        ["--recipe", "r.json", "--abandon-unknown-stage", "--run-id", "x"],
    ):
        with pytest.raises(SystemExit) as exc:
            render_cli.main(argv)
        assert exc.value.code == 2
