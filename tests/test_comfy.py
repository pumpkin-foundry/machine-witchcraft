"""Tests for ComfyUIClient — generic async ComfyUI HTTP transport.

Uses httpx.MockTransport (not MagicMock) so real URL construction, JSON
serialization, and status handling are actually exercised.
"""

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from agent.comfy import ComfyUIClient, ComfyUIError

WORKFLOW: dict[str, object] = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {}}}


def _client_with_handler(handler: httpx.MockTransport) -> ComfyUIClient:
    return ComfyUIClient(base_url="http://fake-comfy", transport=handler)


@pytest.mark.asyncio
async def test_submit_returns_prompt_id_on_well_formed_response() -> None:
    """submit() returns prompt_id when ComfyUI accepts the workflow."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/prompt"
        body = json.loads(request.content)
        assert body["prompt"] == WORKFLOW
        assert "client_id" in body
        return httpx.Response(200, json={"prompt_id": "abc-123", "number": 1, "node_errors": {}})

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        prompt_id = await client.submit(WORKFLOW)
    finally:
        await client.aclose()

    assert prompt_id == "abc-123"


@pytest.mark.asyncio
async def test_submit_raises_comfyui_error_on_node_errors_in_200_body() -> None:
    """submit() raises ComfyUIError when HTTP 200 body contains node_errors."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "prompt_id": None,
                "node_errors": {"6": {"errors": [{"message": "required input missing"}]}},
            },
        )

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        with pytest.raises(ComfyUIError):
            await client.submit(WORKFLOW)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_wait_polls_twice_then_returns_outputs() -> None:
    """wait() polls history (empty, then populated) and returns outputs."""
    calls = {"history": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/history/xyz":
            calls["history"] += 1
            if calls["history"] == 1:
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"xyz": {"outputs": {"9": {"gifs": []}}}})
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        raise AssertionError(f"unexpected path {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        outputs = await client.wait("xyz", poll_interval_s=0.01)
    finally:
        await client.aclose()

    assert outputs == {"9": {"gifs": []}}
    assert calls["history"] == 2


@pytest.mark.asyncio
async def test_wait_raises_comfyui_error_when_prompt_vanishes() -> None:
    """wait() raises ComfyUIError when prompt_id absent from history and queue twice."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={})
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        raise AssertionError(f"unexpected path {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        with pytest.raises(ComfyUIError, match="vanished"):
            await client.wait("gone", poll_interval_s=0.01)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_wait_raises_timeout_error_when_deadline_exceeded() -> None:
    """wait() raises TimeoutError when the job never completes before timeout_s."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={})
        if request.url.path == "/queue":
            return httpx.Response(
                200, json={"queue_running": [[1, "still-running"]], "queue_pending": []}
            )
        raise AssertionError(f"unexpected path {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        with pytest.raises(TimeoutError):
            await client.wait("still-running", timeout_s=0.02, poll_interval_s=0.01)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_download_returns_raw_bytes() -> None:
    """download() GETs /view with query params and returns raw bytes."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/view"
        params = dict(request.url.params)
        assert params == {"filename": "out.mp4", "subfolder": "vids", "type": "output"}
        return httpx.Response(200, content=b"fake-video-bytes")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        data = await client.download(filename="out.mp4", subfolder="vids")
    finally:
        await client.aclose()

    assert data == b"fake-video-bytes"


# --- upload_image() ---------------------------------------------------------


def _digest_name(data: bytes, suffix: str = ".png") -> str:
    return f"mw_{hashlib.sha256(data).hexdigest()[:16]}{suffix}"


@pytest.mark.asyncio
async def test_upload_image_cache_hit_skips_upload(tmp_path: Path) -> None:
    """An existing /view 200 response skips POST /upload/image entirely."""
    data = b"fake-skeleton-png-bytes"
    local_path = tmp_path / "skeleton.png"
    local_path.write_bytes(data)
    expected_name = _digest_name(data)

    upload_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/view":
            params = dict(request.url.params)
            assert params == {"filename": expected_name, "subfolder": "mw_poses", "type": "input"}
            return httpx.Response(200, content=b"already-there")
        if request.url.path == "/upload/image":
            upload_calls.append(request)
            raise AssertionError("upload should have been skipped on cache hit")
        raise AssertionError(f"unexpected path {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        ref = await client.upload_image(local_path)
    finally:
        await client.aclose()

    assert ref == f"mw_poses/{expected_name}"
    assert upload_calls == []


@pytest.mark.asyncio
async def test_upload_image_cache_miss_uploads_with_content_hash_name(tmp_path: Path) -> None:
    """A 404 from /view triggers POST /upload/image with the content-hash filename."""
    data = b"fake-skeleton-png-bytes"
    local_path = tmp_path / "skeleton.png"
    local_path.write_bytes(data)
    expected_name = _digest_name(data)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/view":
            return httpx.Response(404)
        if request.url.path == "/upload/image":
            body = request.content.decode("utf-8", errors="ignore")
            assert expected_name in body
            assert 'name="overwrite"' in body
            assert "false" in body
            return httpx.Response(200, json={"name": expected_name, "subfolder": "mw_poses"})
        raise AssertionError(f"unexpected path {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        ref = await client.upload_image(local_path)
    finally:
        await client.aclose()

    assert ref == f"mw_poses/{expected_name}"


@pytest.mark.asyncio
async def test_upload_image_same_bytes_different_paths_dedupe_to_same_reference(
    tmp_path: Path,
) -> None:
    """Content-addressing: identical bytes at two different local paths map
    to the same server-side reference regardless of local filename/path.
    """
    data = b"identical-bytes"
    path_a = tmp_path / "a.png"
    path_b = tmp_path / "subdir"
    path_b.mkdir()
    path_b = path_b / "b.png"
    path_a.write_bytes(data)
    path_b.write_bytes(data)
    expected_name = _digest_name(data)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/view":
            return httpx.Response(404)
        if request.url.path == "/upload/image":
            return httpx.Response(200, json={"name": expected_name, "subfolder": "mw_poses"})
        raise AssertionError(f"unexpected path {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        ref_a = await client.upload_image(path_a)
        ref_b = await client.upload_image(path_b)
    finally:
        await client.aclose()

    assert ref_a == ref_b == f"mw_poses/{expected_name}"


@pytest.mark.asyncio
async def test_upload_image_view_probe_500_raises_and_skips_upload(tmp_path: Path) -> None:
    """A 500 from /view is a broken pod, not 'file absent' -- must surface."""
    local_path = tmp_path / "skeleton.png"
    local_path.write_bytes(b"data")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/view":
            return httpx.Response(500)
        raise AssertionError(f"unexpected path {request.url.path} -- upload must not be attempted")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await client.upload_image(local_path)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_upload_image_response_missing_name_raises_comfyui_error(tmp_path: Path) -> None:
    """HTTP 200 with a body lacking 'name' is ComfyUI's error-body quirk."""
    local_path = tmp_path / "skeleton.png"
    local_path.write_bytes(b"data")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/view":
            return httpx.Response(404)
        if request.url.path == "/upload/image":
            return httpx.Response(200, json={"error": "something went wrong"})
        raise AssertionError(f"unexpected path {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        with pytest.raises(ComfyUIError):
            await client.upload_image(local_path)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_upload_image_nonexistent_local_path_raises_filenotfounderror(
    tmp_path: Path,
) -> None:
    """A missing local file raises FileNotFoundError before any HTTP request."""
    missing_path = tmp_path / "does_not_exist.png"

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP request expected, got {request.url.path}")

    client = _client_with_handler(httpx.MockTransport(handler))
    try:
        with pytest.raises(FileNotFoundError):
            await client.upload_image(missing_path)
    finally:
        await client.aclose()
