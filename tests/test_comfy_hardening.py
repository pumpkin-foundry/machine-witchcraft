"""Inc 0.5 tests: ComfyUIClient hardening (spec 3.4; matrix RL-*, TN-* client side).

No network: every test uses httpx.MockTransport. Prompt text in fixtures is a
placeholder (SECRET_PROMPT) so the log-leak tests can look for it.
"""

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent.comfy import (
    ComfyUICachedNoOutputError,
    ComfyUIClient,
    ComfyUIError,
    ComfyUIExecutionError,
    ComfyUIInterruptedError,
    ComfyUISubmitError,
    ComfyUISubmitOutcomeUnknownError,
    ComfyUITransportError,
    endpoint_id,
    parse_node_errors,
    parse_system_stats,
)

SECRET_PROMPT = "PLACEHOLDER-PROMPT-TEXT-do-not-log"
WORKFLOW: dict[str, Any] = {
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": SECRET_PROMPT}}
}

# Recorded-shape /prompt 400 body (ids and messages are representative).
BODY_400 = {
    "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed"},
    "node_errors": {
        "42": {
            "errors": [
                {
                    "type": "value_not_in_list",
                    "message": "Value not in list",
                    "details": f"lora_name: '{SECRET_PROMPT}' not in []",
                    "extra_info": {"input_name": "lora_name", "received_value": SECRET_PROMPT},
                }
            ],
            "dependent_outputs": ["9"],
            "class_type": "LoraLoader",
        }
    },
}


def _client(handler: Any, **kw: Any) -> ComfyUIClient:
    return ComfyUIClient(base_url="http://fake-comfy", transport=httpx.MockTransport(handler), **kw)


# --- (3) submit ---------------------------------------------------------------


async def test_submit_http_400_raises_typed_error_with_parsed_node_errors() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(400, json=BODY_400)

    client = _client(handler)
    try:
        with pytest.raises(ComfyUISubmitError) as exc:
            await client.submit(WORKFLOW)
    finally:
        await client.aclose()

    assert calls == ["/prompt"]  # a 400 is never retried
    err = exc.value
    assert err.status_code == 400
    assert err.node_errors[0].node_id == "42"
    assert err.node_errors[0].class_type == "LoraLoader"
    assert err.node_errors[0].errors[0].type == "value_not_in_list"
    assert err.node_errors[0].errors[0].input_name == "lora_name"
    assert SECRET_PROMPT not in str(err)  # details/received_value are dropped


async def test_submit_200_body_with_node_errors_raises_typed_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"prompt_id": None, **BODY_400})

    client = _client(handler)
    try:
        with pytest.raises(ComfyUISubmitError) as exc:
            await client.submit(WORKFLOW)
    finally:
        await client.aclose()
    assert exc.value.node_errors[0].node_id == "42"
    assert isinstance(exc.value, ComfyUIError)


async def test_submit_400_with_non_json_body_still_raises_typed_error() -> None:
    client = _client(lambda r: httpx.Response(400, content=b"<html>bad</html>"))
    try:
        with pytest.raises(ComfyUISubmitError) as exc:
            await client.submit(WORKFLOW)
    finally:
        await client.aclose()
    assert exc.value.node_errors == ()


async def test_submit_transport_error_is_never_retried_and_raises_outcome_unknown() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("slow", request=request)

    client = _client(handler)
    try:
        with pytest.raises(ComfyUISubmitOutcomeUnknownError):
            await client.submit(WORKFLOW)
    finally:
        await client.aclose()
    assert calls == 1


@pytest.mark.parametrize("status", [502, 503, 504])
async def test_submit_gateway_errors_are_outcome_unknown_and_not_retried(status: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status)

    client = _client(handler)
    try:
        with pytest.raises(ComfyUISubmitOutcomeUnknownError):
            await client.submit(WORKFLOW)
    finally:
        await client.aclose()
    assert calls == 1


async def test_submit_500_raises_http_status_error_and_logs_truncated_body_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    big = "x" * 10_000
    client = _client(lambda r: httpx.Response(500, text=big))
    try:
        with caplog.at_level(logging.DEBUG, logger="agent.comfy"):
            with pytest.raises(httpx.HTTPStatusError):
                await client.submit(WORKFLOW)
    finally:
        await client.aclose()
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "truncated" in logged
    assert len(logged) < 2600
    assert SECRET_PROMPT not in logged  # request body is never logged


async def test_submit_success_logs_nothing_containing_the_prompt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client(lambda r: httpx.Response(200, json={"prompt_id": "p1"}))
    try:
        with caplog.at_level(logging.DEBUG):
            assert await client.submit(WORKFLOW) == "p1"
    finally:
        await client.aclose()
    assert SECRET_PROMPT not in "\n".join(r.getMessage() for r in caplog.records)


def test_parse_node_errors_tolerates_garbage() -> None:
    assert parse_node_errors(None) == ()
    assert parse_node_errors({"node_errors": "nope"}) == ()
    parsed = parse_node_errors({"node_errors": {"1": "weird", "2": {"errors": ["x", {}]}}})
    assert [n.node_id for n in parsed] == ["1", "2"]


def test_missing_image_nodes_detects_only_loadimage_image_value_not_in_list() -> None:
    body = {
        "node_errors": {
            "10": {
                "class_type": "LoadImage",
                "errors": [
                    {
                        "type": "value_not_in_list",
                        "message": "m",
                        "extra_info": {"input_name": "image"},
                    }
                ],
            },
            "11": {
                "class_type": "LoraLoader",
                "errors": [
                    {
                        "type": "value_not_in_list",
                        "message": "m",
                        "extra_info": {"input_name": "lora_name"},
                    }
                ],
            },
        }
    }
    err = ComfyUISubmitError(parse_node_errors(body), 400)
    assert err.missing_image_nodes() == ("10",)


# --- (1) wait(): /history status parsing -------------------------------------
# Recorded-shape fixtures. The execution_error payload carries a traceback and
# current_inputs that embed placeholder prompt text, to prove they never leak.

OUTPUTS = {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}

HISTORY_SUCCESS = {
    "p1": {
        "outputs": OUTPUTS,
        "status": {
            "status_str": "success",
            "completed": True,
            "messages": [["execution_start", {}], ["execution_success", {}]],
        },
    }
}
HISTORY_EXECUTION_ERROR = {
    "p1": {
        "outputs": {},
        "status": {
            "status_str": "error",
            "completed": False,
            "messages": [
                ["execution_start", {}],
                [
                    "execution_error",
                    {
                        "node_id": "13",
                        "node_type": "SamplerCustomAdvanced",
                        "exception_type": "torch.OutOfMemoryError",
                        "exception_message": "CUDA out of memory",
                        "traceback": [f"File x.py, line 1, in f  # {SECRET_PROMPT}"],
                        "current_inputs": {"text": [SECRET_PROMPT]},
                        "current_outputs": [],
                    },
                ],
            ],
        },
    }
}
HISTORY_ERROR_MISSING_FIELDS = {
    "p1": {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": []}}
}
HISTORY_INTERRUPTED = {
    "p1": {
        "outputs": {},
        "status": {
            "status_str": "error",
            "completed": False,
            "messages": [
                ["execution_interrupted", {"node_id": "13", "node_type": "KSampler"}],
            ],
        },
    }
}
HISTORY_CACHED_EMPTY = {
    "p1": {
        "outputs": {},
        "status": {
            "status_str": "success",
            "completed": True,
            "messages": [["execution_cached", {"nodes": ["9"]}], ["execution_success", {}]],
        },
    }
}
HISTORY_NO_STATUS_WITH_OUTPUTS = {"p1": {"outputs": OUTPUTS}}
HISTORY_NO_STATUS_EMPTY = {"p1": {"outputs": {}}}


def _history_handler(history: dict[str, Any], queue_has_job: bool = False) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json=history)
        if request.url.path == "/queue":
            running = [[1, "p1"]] if queue_has_job else []
            return httpx.Response(200, json={"queue_running": running, "queue_pending": []})
        raise AssertionError(request.url.path)

    return handler


async def _wait(history: dict[str, Any], **kw: Any) -> dict[str, Any]:
    client = _client(_history_handler(history, **kw))
    try:
        return await client.wait("p1", poll_interval_s=0.001, timeout_s=kw.get("t", 0.3))
    finally:
        await client.aclose()


async def test_wait_success_status_returns_outputs() -> None:
    assert await _wait(HISTORY_SUCCESS) == OUTPUTS


async def test_wait_execution_error_raises_with_only_safe_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ComfyUIExecutionError) as exc:
            await _wait(HISTORY_EXECUTION_ERROR)
    err = exc.value
    assert (err.node_id, err.node_type) == ("13", "SamplerCustomAdvanced")
    assert err.exception_type == "torch.OutOfMemoryError"
    assert err.exception_message == "CUDA out of memory"
    text = str(err) + repr(err) + "\n".join(r.getMessage() for r in caplog.records)
    assert SECRET_PROMPT not in text
    assert "traceback" not in text.lower()
    assert "current_inputs" not in text
    # kept in memory only, for debugging, never formatted
    assert err._private_current_inputs == {"text": [SECRET_PROMPT]}


async def test_wait_execution_error_with_missing_fields_has_none_not_keyerror() -> None:
    with pytest.raises(ComfyUIExecutionError) as exc:
        await _wait(HISTORY_ERROR_MISSING_FIELDS)
    assert exc.value.node_id is None
    assert exc.value.exception_message is None


async def test_wait_execution_interrupted_raises_interrupted_error() -> None:
    with pytest.raises(ComfyUIInterruptedError) as exc:
        await _wait(HISTORY_INTERRUPTED)
    assert exc.value.node_id == "13"


async def test_wait_completed_with_empty_outputs_raises_cached_no_output_error() -> None:
    with pytest.raises(ComfyUICachedNoOutputError):
        await _wait(HISTORY_CACHED_EMPTY)


async def test_wait_no_status_key_with_outputs_is_success() -> None:
    assert await _wait(HISTORY_NO_STATUS_WITH_OUTPUTS) == OUTPUTS


async def test_wait_no_status_key_with_empty_outputs_is_not_success() -> None:
    """Empty outputs without a status block prove nothing: keep polling to the deadline."""
    with pytest.raises(TimeoutError):
        await _wait(HISTORY_NO_STATUS_EMPTY, queue_has_job=True)


async def test_wait_error_is_a_comfyui_error_for_backward_compatibility() -> None:
    with pytest.raises(ComfyUIError):
        await _wait(HISTORY_EXECUTION_ERROR)


# --- (2) transport retries ---------------------------------------------------


async def test_wait_survives_a_tunnel_blip_and_returns_the_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TN-05 client side: ConnectError for several polls, then recovery."""
    history_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal history_calls
        if request.url.path.startswith("/history/"):
            history_calls += 1
            if history_calls <= 4:
                raise httpx.ConnectError("tunnel down", request=request)
            return httpx.Response(200, json=HISTORY_SUCCESS)
        raise AssertionError(request.url.path)

    client = _client(handler)
    try:
        with caplog.at_level(logging.WARNING, logger="agent.comfy"):
            out = await client.wait("p1", poll_interval_s=0.001, timeout_s=5)
    finally:
        await client.aclose()
    assert out == OUTPUTS
    retries = [r for r in caplog.records if "poll retry" in r.getMessage()]
    assert len(retries) == 4
    assert all(r.levelno == logging.WARNING for r in retries)
    assert "ConnectError" in retries[0].getMessage()


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadTimeout("t"),
        httpx.ConnectTimeout("t"),
        httpx.WriteError("t"),
        httpx.PoolTimeout("t"),
        httpx.RemoteProtocolError("t"),
    ],
    ids=lambda e: type(e).__name__,
)
async def test_wait_retries_each_transport_error_class(exc: httpx.TransportError) -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        if n == 1:
            raise exc
        return httpx.Response(200, json=HISTORY_SUCCESS)

    client = _client(handler)
    try:
        assert await client.wait("p1", poll_interval_s=0.001, timeout_s=5) == OUTPUTS
    finally:
        await client.aclose()
    assert n == 2


async def test_wait_retries_502_then_succeeds() -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        if n <= 2:
            return httpx.Response(502, text="<html>Bad Gateway</html>")
        return httpx.Response(200, json=HISTORY_SUCCESS)

    client = _client(handler)
    try:
        assert await client.wait("p1", poll_interval_s=0.001, timeout_s=5) == OUTPUTS
    finally:
        await client.aclose()
    assert n == 3


async def test_wait_retry_budget_exhaustion_raises_transport_error() -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        raise httpx.ConnectError("down", request=request)

    client = _client(handler, max_consecutive_failures=3)
    try:
        with pytest.raises(ComfyUITransportError, match="3 consecutive"):
            await client.wait("p1", poll_interval_s=0.001, timeout_s=30)
    finally:
        await client.aclose()
    assert n == 3


async def test_wait_success_resets_the_consecutive_failure_budget() -> None:
    """Failures interleaved with successes never exhaust a budget of 2."""
    history_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal history_calls
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [[1, "p1"]], "queue_pending": []})
        history_calls += 1
        if history_calls % 2 == 1 and history_calls < 9:
            raise httpx.ReadTimeout("t", request=request)
        if history_calls < 10:
            return httpx.Response(200, json={})
        return httpx.Response(200, json=HISTORY_SUCCESS)

    client = _client(handler, max_consecutive_failures=2)
    try:
        assert await client.wait("p1", poll_interval_s=0.001, timeout_s=10) == OUTPUTS
    finally:
        await client.aclose()


async def test_wait_persistent_transport_failure_hits_the_deadline_with_resume_hint() -> None:
    """TN-06 client side: the error says the job may still be running."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    client = _client(handler, max_consecutive_failures=10_000)
    try:
        with pytest.raises(TimeoutError, match="may still be running"):
            await client.wait("p1", poll_interval_s=0.01, timeout_s=0.1)
    finally:
        await client.aclose()


@pytest.mark.parametrize("status", [400, 401, 404, 500])
async def test_wait_never_retries_non_gateway_http_errors(status: int) -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        return httpx.Response(status, text="nope")

    client = _client(handler)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await client.wait("p1", poll_interval_s=0.001, timeout_s=5)
    finally:
        await client.aclose()
    assert n == 1


async def test_is_pending_retries_503_on_queue() -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        if n == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"queue_running": [[1, "p1"]], "queue_pending": []})

    client = _client(handler)
    try:
        assert await client.is_pending("p1", poll_interval_s=0.001) is True
    finally:
        await client.aclose()
    assert n == 2


async def test_on_transport_error_hook_is_called_and_hook_failure_is_not_fatal() -> None:
    seen: list[str] = []
    n = 0

    async def hook(err: Exception) -> None:
        seen.append(type(err).__name__)
        raise RuntimeError("hook exploded")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        if n == 1:
            raise httpx.ReadError("r", request=request)
        return httpx.Response(200, json=HISTORY_SUCCESS)

    client = _client(handler, on_transport_error=hook)
    try:
        assert await client.wait("p1", poll_interval_s=0.001, timeout_s=5) == OUTPUTS
    finally:
        await client.aclose()
    assert seen == ["ReadError"]


async def test_retry_logs_contain_no_response_body(caplog: pytest.LogCaptureFixture) -> None:
    n = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        if n == 1:
            return httpx.Response(502, text=f"body with {SECRET_PROMPT}")
        return httpx.Response(200, json=HISTORY_SUCCESS)

    client = _client(handler)
    try:
        with caplog.at_level(logging.DEBUG):
            await client.wait("p1", poll_interval_s=0.001, timeout_s=5)
    finally:
        await client.aclose()
    assert SECRET_PROMPT not in "\n".join(r.getMessage() for r in caplog.records)


# --- (4) upload cache keyed by endpoint; stale-cache retry once -----------------


def _png(tmp_path: Path, name: str = "a.png", data: bytes = b"png-bytes-A") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


class FakeServer:
    """In-memory ComfyUI input/ dir: /view probe, /upload/image, /prompt validation."""

    def __init__(self) -> None:
        self.files: set[str] = set()
        self.uploads = 0
        self.prompts = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/view":
            name = request.url.params["filename"]
            sub = request.url.params["subfolder"]
            return httpx.Response(200 if f"{sub}/{name}" in self.files else 404)
        if path == "/upload/image":
            self.uploads += 1
            body = request.content.decode("latin-1")
            name = body.split('filename="', 1)[1].split('"', 1)[0]
            self.files.add(f"mw_poses/{name}")
            return httpx.Response(200, json={"name": name, "subfolder": "mw_poses"})
        if path == "/prompt":
            self.prompts += 1
            wf = json.loads(request.content)["prompt"]
            bad = {
                nid: n
                for nid, n in wf.items()
                if n["class_type"] == "LoadImage" and n["inputs"]["image"] not in self.files
            }
            if bad:
                node_errors = {
                    nid: {
                        "class_type": "LoadImage",
                        "errors": [
                            {
                                "type": "value_not_in_list",
                                "message": "Value not in list",
                                "extra_info": {"input_name": "image"},
                            }
                        ],
                    }
                    for nid in bad
                }
                return httpx.Response(400, json={"error": {}, "node_errors": node_errors})
            return httpx.Response(200, json={"prompt_id": "p-ok"})
        raise AssertionError(path)


def test_endpoint_id_normalises_case_default_ports_and_trailing_slash() -> None:
    assert endpoint_id("HTTP://LocalHost:8188/") == "http://localhost:8188"
    assert endpoint_id("http://localhost:80") == "http://localhost"
    assert endpoint_id("https://x.example:443/api/") == "https://x.example/api"
    assert endpoint_id("http://localhost:8189") != endpoint_id("http://localhost:8188")


async def test_upload_cache_same_digest_on_two_endpoints_does_not_collide(
    tmp_path: Path,
) -> None:
    server_a, server_b = FakeServer(), FakeServer()
    servers = {"a": server_a, "b": server_b}

    def handler(request: httpx.Request) -> httpx.Response:
        return servers["a" if request.url.port == 8188 else "b"].handler(request)

    client = ComfyUIClient(base_url="http://localhost:8188", transport=httpx.MockTransport(handler))
    path = _png(tmp_path)
    try:
        ref_a = await client.upload_image(path)
        assert server_a.uploads == 1
        client.retarget("http://localhost:8189")  # pod replaced: new endpoint
        ref_b = await client.upload_image(path)
    finally:
        await client.aclose()
    assert ref_a == ref_b  # content-addressed name is the same...
    assert server_b.uploads == 1  # ...but the cache did NOT answer for endpoint B
    assert len({k[0] for k in client._upload_cache}) == 2


async def test_clear_upload_cache_forces_a_fresh_probe(tmp_path: Path) -> None:
    server = FakeServer()
    client = _client(server.handler)
    path = _png(tmp_path)
    try:
        await client.upload_image(path)
        server.files.clear()  # server lost its input dir
        await client.upload_image(path)  # cache hit: stale reference
        assert server.uploads == 1
        client.clear_upload_cache()
        await client.upload_image(path)
    finally:
        await client.aclose()
    assert server.uploads == 2


def _load_image_workflow(ref: str) -> dict[str, Any]:
    return {"10": {"class_type": "LoadImage", "inputs": {"image": ref}}}


async def test_submit_with_stale_cached_image_reuploads_and_retries_exactly_once(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    client = _client(server.handler)
    path = _png(tmp_path)
    try:
        ref = await client.upload_image(path)
        server.files.clear()  # pod restarted with an empty input dir; cache is stale
        prompt_id = await client.submit(_load_image_workflow(ref))
    finally:
        await client.aclose()
    assert prompt_id == "p-ok"
    assert server.prompts == 2  # first rejected, second accepted: one retry
    assert server.uploads == 2  # the image was re-uploaded


async def test_submit_stale_image_retry_happens_only_once_when_still_failing(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    client = _client(server.handler)
    path = _png(tmp_path)
    try:
        ref = await client.upload_image(path)
        server.files.clear()

        real = server.handler

        def never_stores(request: httpx.Request) -> httpx.Response:
            resp = real(request)
            if request.url.path == "/upload/image":
                server.files.clear()  # upload "succeeds" but the file never appears
            return resp

        client._client._transport = httpx.MockTransport(never_stores)  # type: ignore[attr-defined]
        with pytest.raises(ComfyUISubmitError):
            await client.submit(_load_image_workflow(ref))
    finally:
        await client.aclose()
    assert server.prompts == 2  # original + exactly one retry, never a loop


async def test_submit_missing_image_not_uploaded_by_this_client_fails_fast() -> None:
    server = FakeServer()
    client = _client(server.handler)
    try:
        with pytest.raises(ComfyUISubmitError):
            await client.submit(_load_image_workflow("mw_poses/never_uploaded.png"))
    finally:
        await client.aclose()
    assert server.prompts == 1


async def test_submit_other_node_errors_are_never_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json=BODY_400)

    client = _client(handler)
    try:
        with pytest.raises(ComfyUISubmitError):
            await client.submit(WORKFLOW)
    finally:
        await client.aclose()
    assert calls == 1


# --- (5) system_stats ---------------------------------------------------------


async def test_system_stats_returns_typed_result() -> None:
    body = {
        "system": {
            "os": "posix",
            "comfyui_version": "0.3.50",
            "python_version": "3.12.3",
            "pytorch_version": "2.7.0",
        },
        "devices": [
            {
                "name": "cuda:0 NVIDIA A40",
                "type": "cuda",
                "vram_total": 48_000,
                "vram_free": 40_000,
                "torch_vram_total": 1,
                "torch_vram_free": 2,
            }
        ],
    }
    client = _client(lambda r: httpx.Response(200, json=body))
    try:
        stats = await client.system_stats()
    finally:
        await client.aclose()
    assert stats.comfyui_version == "0.3.50"
    assert stats.devices[0].vram_free == 40_000


def test_parse_system_stats_is_tolerant_of_missing_and_wrong_typed_fields() -> None:
    assert parse_system_stats(None).devices == ()
    stats = parse_system_stats(
        {"system": "oops", "devices": [None, {"vram_total": "big", "name": 7}, {"type": "cpu"}]}
    )
    assert stats.comfyui_version is None
    assert [d.type for d in stats.devices] == [None, "cpu"]
    assert stats.devices[0].vram_total is None


async def test_system_stats_5xx_raises_http_status_error() -> None:
    client = _client(lambda r: httpx.Response(500, text="boom"))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await client.system_stats()
    finally:
        await client.aclose()
