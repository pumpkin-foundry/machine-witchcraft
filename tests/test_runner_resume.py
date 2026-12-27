"""H4 resume safety: never resubmit a stage whose previous attempt may be on the server."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from agent.comfy import (
    ComfyUIExecutionDetails,
    ComfyUIExecutionError,
    ComfyUISubmitError,
    ComfyUISubmitOutcomeUnknownError,
)
from agent.pod.models import OutputRef
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, load_lora_catalog
from agent.runner import StageOutcomeUnknownError, StageStateFile, run_recipe
from tests.recipe_helpers import seed_run_json
from tests.test_runner import TEMPLATE_PATH, FakeComfyRunnerClient, _h6_recipe


def _run(tmp_path: Path, client: FakeComfyRunnerClient, run_id: str, *, resume: bool) -> Any:
    return run_recipe(
        _h6_recipe(),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=tmp_path,
        seed=920001,
        run_id=run_id,
        resume=resume,
    )


def _state(tmp_path: Path, run_id: str, name: str = "0_pose_lock") -> StageStateFile:
    return StageStateFile.model_validate_json(
        (tmp_path / "runs" / run_id / f"{name}.stage.json").read_text(encoding="utf-8")
    )


def _seed_state(tmp_path: Path, run_id: str, **kw: Any) -> None:
    seed_run_json(tmp_path, run_id, _h6_recipe())
    run_dir = tmp_path / "runs" / run_id
    base: dict[str, Any] = {
        "stage_index": 0,
        "stage_name": "pose_lock",
        "filename_prefix": f"mw/{run_id[:8]}_0_1",
        "updated_at": "2026-12-14T10:00:00Z",
    }
    base.update(kw)
    (run_dir / "0_pose_lock.stage.json").write_text(
        json.dumps(StageStateFile(**base).model_dump(mode="json")), encoding="utf-8"
    )


async def test_submit_outcome_unknown_then_resume_submits_exactly_one_prompt(
    tmp_path: Path,
) -> None:
    run_id = str(uuid.uuid4())
    client = FakeComfyRunnerClient()
    client.submit_unknown_once = True  # the POST reached the server, the response was lost

    with pytest.raises(ComfyUISubmitOutcomeUnknownError):
        await _run(tmp_path, client, run_id, resume=False)
    st = _state(tmp_path, run_id)
    assert st.state == "submitting"
    assert st.client_id is not None
    assert client.client_ids == [st.client_id]  # the persisted id is the one that was sent
    assert len(client.submitted) == 1

    manifest = await _run(tmp_path, client, run_id, resume=True)
    assert manifest.status == "completed"
    stage0 = [
        w["9"]["inputs"]["filename_prefix"]
        for w in client.submitted
        if w["9"]["inputs"]["filename_prefix"].startswith(f"mw/{run_id}_0_1_")
    ]
    assert len(stage0) == 1  # stage 0 was NEVER submitted a second time


async def test_submitting_with_no_trace_on_server_raises_outcome_unknown_not_resubmit(
    tmp_path: Path,
) -> None:
    run_id = str(uuid.uuid4())
    _seed_state(tmp_path, run_id, state="submitting", client_id="cid-1")
    client = FakeComfyRunnerClient()
    with pytest.raises(StageOutcomeUnknownError, match="refusing blind resubmit"):
        await _run(tmp_path, client, run_id, resume=True)
    assert client.submitted == []


async def test_planned_with_output_on_disk_is_recovered_without_submitting(
    tmp_path: Path,
) -> None:
    run_id = str(uuid.uuid4())
    _seed_state(tmp_path, run_id, state="planned")
    client = FakeComfyRunnerClient()
    client.disk_outputs[f"mw/{run_id[:8]}_0_1"] = [
        OutputRef(filename="x_00001_.png", subfolder="mw")
    ]
    manifest = await _run(tmp_path, client, run_id, resume=True)
    assert manifest.status == "completed"
    prefixes = [w["9"]["inputs"]["filename_prefix"] for w in client.submitted]
    assert len(prefixes) == 1  # only stage 1
    assert prefixes[0].startswith(f"mw/{run_id}_1_1_")


async def test_planned_with_no_trace_is_safe_to_submit_once_with_same_attempt(
    tmp_path: Path,
) -> None:
    run_id = str(uuid.uuid4())
    _seed_state(tmp_path, run_id, state="planned")
    client = FakeComfyRunnerClient()
    await _run(tmp_path, client, run_id, resume=True)
    assert client.submitted[0]["9"]["inputs"]["filename_prefix"].startswith(f"mw/{run_id}_0_1_")
    assert len(client.submitted) == 2


async def test_completed_state_downloads_stored_output_ref_without_submitting(
    tmp_path: Path,
) -> None:
    run_id = str(uuid.uuid4())
    _seed_state(
        tmp_path,
        run_id,
        state="completed",
        prompt_id="p9",
        output_ref={"filename": "kept.png", "subfolder": "mw", "type": "output"},
    )
    client = FakeComfyRunnerClient()
    client.wait_raises = True  # history is gone; the stored ref is what recovers it
    manifest = await _run(tmp_path, client, run_id, resume=True)
    assert manifest.status == "completed"
    assert (tmp_path / "runs" / run_id / "0_pose_lock.png").exists()
    assert all(
        not w["9"]["inputs"]["filename_prefix"].startswith(f"mw/{run_id}_0_1_")
        for w in client.submitted
    )


async def test_completed_without_output_ref_or_trace_is_outcome_unknown(tmp_path: Path) -> None:
    run_id = str(uuid.uuid4())
    _seed_state(tmp_path, run_id, state="completed", prompt_id="p9")
    client = FakeComfyRunnerClient()
    client.wait_raises = True
    with pytest.raises(StageOutcomeUnknownError):
        await _run(tmp_path, client, run_id, resume=True)
    assert client.submitted == []


async def test_output_ref_is_persisted_at_completed(tmp_path: Path) -> None:
    run_id = str(uuid.uuid4())
    await _run(tmp_path, FakeComfyRunnerClient(), run_id, resume=False)
    st = _state(tmp_path, run_id)
    assert st.state == "downloaded"
    assert st.output_ref is not None
    assert st.output_ref["filename"].endswith(".png")


async def test_retry_after_recorded_failure_uses_a_new_attempt_and_prefix(
    tmp_path: Path,
) -> None:
    run_id = str(uuid.uuid4())
    client = FakeComfyRunnerClient()
    client.wait_error = ComfyUIExecutionError(ComfyUIExecutionDetails(node_id="3"))
    with pytest.raises(ComfyUIExecutionError):
        await _run(tmp_path, client, run_id, resume=False)
    failed = _state(tmp_path, run_id)
    assert failed.state == "failed"
    assert failed.attempt == 1

    # A stale output of the failed attempt exists under attempt 1's prefix; it must NOT be used.
    retry = FakeComfyRunnerClient()
    retry.disk_outputs[failed.filename_prefix] = [OutputRef(filename="stale.png", subfolder="mw")]
    await _run(tmp_path, retry, run_id, resume=True)
    assert retry.submitted[0]["9"]["inputs"]["filename_prefix"].startswith(f"mw/{run_id}_0_2_")
    st = _state(tmp_path, run_id)
    assert st.attempt == 2
    assert st.output_ref is not None
    assert st.output_ref["filename"] != "stale.png"


async def test_submit_rejected_by_validation_is_recorded_failed(tmp_path: Path) -> None:
    run_id = str(uuid.uuid4())
    client = FakeComfyRunnerClient()
    client.submit_error = ComfyUISubmitError((), 400)
    with pytest.raises(ComfyUISubmitError):
        await _run(tmp_path, client, run_id, resume=False)
    st = _state(tmp_path, run_id)
    assert st.state == "failed"
    assert st.client_id is not None


def test_inflight_prompt_ids_matches_saveimage_prefix_in_running_and_pending() -> None:
    from render_cli import inflight_prompt_ids

    def _entry(pid: str, prefix: str) -> list[Any]:
        return [1, pid, {"9": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix}}}]

    queue = {
        "queue_running": [_entry("a", "mw/x_0_1")],
        "queue_pending": [_entry("b", "mw/x_1_1"), ["bad"], [1, "c", "not-a-graph"]],
    }
    assert inflight_prompt_ids(queue, "mw/x_0_1") == ["a"]
    assert inflight_prompt_ids(queue, "mw/x_1_1") == ["b"]
    assert inflight_prompt_ids(queue, "mw/x_0_10") == []


async def test_comfy_client_submit_sends_the_callers_client_id_and_snapshots() -> None:
    import httpx

    from agent.comfy import ComfyUIClient

    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/prompt":
            seen["client_id"] = json.loads(request.content)["client_id"]
            return httpx.Response(200, json={"prompt_id": "p1", "node_errors": {}})
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        return httpx.Response(200, json={"p1": {"outputs": {}}})

    client = ComfyUIClient(base_url="http://fake-comfy", transport=httpx.MockTransport(handler))
    try:
        assert await client.submit({"1": {}}, client_id="my-id") == "p1"
        assert seen["client_id"] == "my-id"
        assert await client.queue_snapshot() == {"queue_running": [], "queue_pending": []}
        assert "p1" in await client.history_snapshot()
        assert "p1" in await client.history_snapshot("p1")
    finally:
        await client.aclose()
