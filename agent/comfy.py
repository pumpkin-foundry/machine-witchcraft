"""Generic async HTTP transport for ComfyUI.

This module is intentionally NOT video-specific: it provides the low-level
submit/poll/download primitives ComfyUI's HTTP API exposes and is reused by
the image pipeline (agent/image.py) and any future backend that talks to ComfyUI.

Key behavioral notes (see docstrings for full contracts):
- ComfyUI can return HTTP 200 with an error body — status code alone is not
  a reliable success signal, we inspect the JSON payload too.
- ``wait`` has an intentionally large default timeout (40 minutes) because
  first-run weight downloads on a cold pod can take 20+ minutes with zero
  progress signal.
- Privacy: request bodies (workflows contain prompt text) are never logged,
  and server bodies are logged only truncated to ``MAX_LOGGED_BODY_BYTES``.
  ComfyUI's ``current_inputs`` / ``traceback`` execution-error fields can
  contain prompt text, so they are never logged and never put in exception
  messages.
- Client-supplied ``prompt_id`` is deliberately NOT implemented: the pinned
  server's support is unverified and ComfyUI does not de-duplicate on it, so
  a retry could still double-queue. Submit is therefore never auto-retried;
  an unknown outcome raises ``ComfyUISubmitOutcomeUnknownError`` for the
  caller/operator to resolve (check ``/history`` and ``/queue``).
"""

import asyncio
import hashlib
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONSECUTIVE_FAILURES = 20
"""Default consecutive polling-failure budget (spec 3.4 item 2)."""

MAX_LOGGED_BODY_BYTES = 2048
"""Upper bound on how much of any server response body is ever logged."""


def _comfy_base_url() -> str:
    """Get ComfyUI server base URL from environment.

    Returns:
        Base URL for the ComfyUI API (default: http://localhost:8188).
    """
    return os.getenv("COMFYUI_URL", "http://localhost:8188")


class ComfyUIError(RuntimeError):
    """Raised when ComfyUI reports an application-level error.

    Covers both HTTP-200-with-error-body responses from /prompt and
    workers that vanish from queue and history mid-job. Base class of every
    typed error below, so ``except ComfyUIError`` keeps catching them all.
    """


@dataclass(frozen=True)
class NodeValidationError:
    """One validation problem on one node, as reported in ``node_errors``.

    Only the error type, message and offending input *name* are kept. The
    server's ``details`` and ``extra_info.received_value`` fields can echo
    user-supplied text (prompts), so they are dropped.
    """

    type: str | None
    message: str | None
    input_name: str | None = None


@dataclass(frozen=True)
class NodeErrors:
    """Parsed ``node_errors`` entry for one node id."""

    node_id: str
    class_type: str | None
    errors: tuple[NodeValidationError, ...]


def _truncate(text: str, limit: int = MAX_LOGGED_BODY_BYTES) -> str:
    """Truncate ``text`` to at most ``limit`` characters, marking the cut."""
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


def parse_node_errors(body: object) -> tuple[NodeErrors, ...]:
    """Parse the ``node_errors`` mapping of a /prompt response, tolerantly.

    Args:
        body: The decoded JSON response (anything; malformed input yields ``()``).

    Returns:
        One ``NodeErrors`` per node id, with only ids, class types and error
        type/message/input-name kept.
    """
    if not isinstance(body, dict):
        return ()
    raw = body.get("node_errors")
    if not isinstance(raw, dict):
        return ()
    parsed: list[NodeErrors] = []
    for node_id, entry in raw.items():
        if not isinstance(entry, dict):
            parsed.append(NodeErrors(str(node_id), None, ()))
            continue
        items: list[NodeValidationError] = []
        for err in entry.get("errors") or []:
            if not isinstance(err, dict):
                continue
            extra = err.get("extra_info")
            input_name = extra.get("input_name") if isinstance(extra, dict) else None
            items.append(
                NodeValidationError(
                    type=_str_or_none(err.get("type")),
                    message=_str_or_none(err.get("message")),
                    input_name=_str_or_none(input_name),
                )
            )
        parsed.append(NodeErrors(str(node_id), _str_or_none(entry.get("class_type")), tuple(items)))
    return tuple(parsed)


def _details_from_payload(payload: object) -> ComfyUIExecutionDetails:
    """Extract the four safe fields from an execution_* message payload."""
    if not isinstance(payload, dict):
        return ComfyUIExecutionDetails()
    node_id = payload.get("node_id")
    return ComfyUIExecutionDetails(
        node_id=None if node_id is None else str(node_id),
        node_type=_str_or_none(payload.get("node_type")),
        exception_type=_str_or_none(payload.get("exception_type")),
        exception_message=_str_or_none(payload.get("exception_message")),
    )


def _interpret_history_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Decide what a /history entry means.

    Returns:
        The outputs dict when the job finished successfully, or ``None`` when
        it is not finished yet (caller keeps polling).

    Raises:
        ComfyUIExecutionError / ComfyUIInterruptedError / ComfyUICachedNoOutputError:
            see ``ComfyUIClient.wait``.
    """
    raw_outputs = entry.get("outputs")
    outputs: dict[str, Any] = raw_outputs if isinstance(raw_outputs, dict) else {}
    status = entry.get("status")
    if not isinstance(status, dict):
        # Older servers: no status block. Only non-empty outputs prove success.
        return outputs if outputs else None

    messages = status.get("messages")
    error_payload: object = None
    interrupted_payload: object = None
    has_error = False
    has_interrupt = False
    for message in messages if isinstance(messages, list) else []:
        if not (isinstance(message, (list, tuple)) and len(message) >= 1):
            continue
        kind = message[0]
        payload = message[1] if len(message) > 1 else None
        if kind == "execution_error" and not has_error:
            has_error, error_payload = True, payload
        elif kind == "execution_interrupted" and not has_interrupt:
            has_interrupt, interrupted_payload = True, payload

    if has_interrupt and not has_error:
        raise ComfyUIInterruptedError(_details_from_payload(interrupted_payload))
    if has_error or status.get("status_str") == "error":
        details = _details_from_payload(error_payload)
        traceback = error_payload.get("traceback") if isinstance(error_payload, dict) else None
        current_inputs = (
            error_payload.get("current_inputs") if isinstance(error_payload, dict) else None
        )
        raise ComfyUIExecutionError(details, traceback=traceback, current_inputs=current_inputs)
    if status.get("completed") is True:
        if outputs:
            return outputs
        raise ComfyUICachedNoOutputError(
            "job completed with empty outputs (fully cached rerun); resubmit with a "
            "cache-busting change or locate the earlier output by its filename_prefix"
        )
    return None  # still running / not completed


_RETRYABLE_STATUS = frozenset({502, 503, 504})
"""Gateway-style failures: transient on polling GETs, outcome-unknown on submit."""


def _safe_node_errors(resp: httpx.Response) -> tuple[NodeErrors, ...]:
    """Parse node errors from a response whose body may not be JSON."""
    try:
        return parse_node_errors(resp.json())
    except ValueError:
        return ()


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


class ComfyUISubmitError(ComfyUIError):
    """ComfyUI rejected a submitted workflow (HTTP 400 or a 200 error body).

    Never retried by the transport layer: the workflow itself is invalid.

    Attributes:
        node_errors: Parsed per-node validation problems (ids, class types,
            error type/message only).
        status_code: HTTP status of the response.
    """

    def __init__(self, node_errors: tuple[NodeErrors, ...], status_code: int) -> None:
        self.node_errors = node_errors
        self.status_code = status_code
        summary = "; ".join(
            f"node {n.node_id} ({n.class_type}): "
            + ", ".join(f"{e.type}: {e.message}" for e in n.errors)
            for n in node_errors
        )
        super().__init__(
            f"ComfyUI rejected workflow submission (HTTP {status_code}): "
            f"{_truncate(summary or 'no node_errors in response')}"
        )

    def missing_image_nodes(self) -> tuple[str, ...]:
        """Ids of LoadImage nodes whose ``image`` input is not on the server."""
        return tuple(
            n.node_id
            for n in self.node_errors
            if n.class_type == "LoadImage"
            and any(e.input_name == "image" and e.type == "value_not_in_list" for e in n.errors)
        )


class ComfyUISubmitOutcomeUnknownError(ComfyUIError):
    """A submit may or may not have reached the server (transport error, 502/503/504).

    The client NEVER auto-retries a submit: ComfyUI does not de-duplicate, so a
    retry could queue the job twice. The caller/operator must check
    ``/history`` and ``/queue`` before deciding to resubmit.
    """


class ComfyUISubmitNotSentError(ComfyUISubmitOutcomeUnknownError):
    """The submit provably never left this machine (TCP connect refused / timed out).

    Subclasses ``ComfyUISubmitOutcomeUnknownError`` so existing ``except`` clauses keep working;
    callers that care (the runner) check this class FIRST: nothing was queued, retrying is safe.
    """


@dataclass
class ComfyUIExecutionDetails:
    """Fields of an ``execution_error`` / ``execution_interrupted`` message."""

    node_id: str | None = None
    node_type: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None


class ComfyUIExecutionError(ComfyUIError):
    """A job started and then failed inside a node.

    The message and the public attributes carry only ``node_id``, ``node_type``,
    ``exception_type`` and ``exception_message``. ComfyUI's ``traceback`` and
    ``current_inputs`` are kept in memory on ``_private_traceback`` /
    ``_private_current_inputs`` (they can contain prompt text) and are never
    logged or formatted into text.
    """

    def __init__(
        self,
        details: ComfyUIExecutionDetails,
        *,
        traceback: object = None,
        current_inputs: object = None,
    ) -> None:
        self.node_id = details.node_id
        self.node_type = details.node_type
        self.exception_type = details.exception_type
        self.exception_message = details.exception_message
        self._private_traceback = traceback
        self._private_current_inputs = current_inputs
        super().__init__(
            f"ComfyUI execution error in node {self.node_id} ({self.node_type}): "
            f"{self.exception_type}: {_truncate(self.exception_message or '')}"
        )


class ComfyUIInterruptedError(ComfyUIError):
    """The job was interrupted server-side (``execution_interrupted``)."""

    def __init__(self, details: ComfyUIExecutionDetails) -> None:
        self.node_id = details.node_id
        self.node_type = details.node_type
        super().__init__(f"ComfyUI job interrupted at node {self.node_id} ({self.node_type})")


class ComfyUICachedNoOutputError(ComfyUIError):
    """The job completed successfully but produced no outputs.

    ComfyUI skips nodes whose inputs are unchanged since a previous run, so a
    byte-identical resubmission can finish with ``completed: true`` and an
    empty ``outputs`` map (a fully cached rerun). This is explicitly NOT a
    success: there is no file to download. The caller either resubmits with a
    cache-busting change (for example a different seed) or locates the earlier
    output on disk by its deterministic ``filename_prefix``.
    """


class ComfyUITransportError(ComfyUIError):
    """Polling gave up: too many consecutive transport failures."""


def endpoint_id(base_url: str) -> str:
    """Normalise a base URL into a stable identity for one ComfyUI endpoint.

    Lower-cases scheme and host, drops default ports, the path's trailing
    slash, query and fragment, so ``HTTP://Localhost:8188/`` and
    ``http://localhost:8188`` are the same endpoint.
    """
    parts = urlsplit(base_url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    if port is not None and (scheme, port) not in {("http", 80), ("https", 443)}:
        host = f"{host}:{port}"
    return f"{scheme}://{host}{parts.path.rstrip('/')}"


@dataclass(frozen=True)
class DeviceStats:
    """One GPU/CPU device from ``/system_stats``; every field may be missing."""

    name: str | None = None
    type: str | None = None
    vram_total: int | None = None
    vram_free: int | None = None
    torch_vram_total: int | None = None
    torch_vram_free: int | None = None


@dataclass(frozen=True)
class SystemStats:
    """Typed, tolerant view of ``GET /system_stats``.

    Missing or wrongly-typed fields become ``None`` (or an empty device
    list), never an exception, because older/newer servers differ.
    """

    comfyui_version: str | None = None
    python_version: str | None = None
    pytorch_version: str | None = None
    os: str | None = None
    devices: tuple[DeviceStats, ...] = ()


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_system_stats(body: object) -> SystemStats:
    """Parse a ``/system_stats`` JSON body without raising on odd shapes."""
    if not isinstance(body, dict):
        return SystemStats()
    system = body.get("system")
    system = system if isinstance(system, dict) else {}
    devices: list[DeviceStats] = []
    raw_devices = body.get("devices")
    for dev in raw_devices if isinstance(raw_devices, list) else []:
        if not isinstance(dev, dict):
            continue
        devices.append(
            DeviceStats(
                name=_str_or_none(dev.get("name")),
                type=_str_or_none(dev.get("type")),
                vram_total=_int_or_none(dev.get("vram_total")),
                vram_free=_int_or_none(dev.get("vram_free")),
                torch_vram_total=_int_or_none(dev.get("torch_vram_total")),
                torch_vram_free=_int_or_none(dev.get("torch_vram_free")),
            )
        )
    return SystemStats(
        comfyui_version=_str_or_none(system.get("comfyui_version")),
        python_version=_str_or_none(system.get("python_version")),
        pytorch_version=_str_or_none(system.get("pytorch_version")),
        os=_str_or_none(system.get("os")),
        devices=tuple(devices),
    )


@dataclass
class _RetryState:
    """Consecutive polling-failure counter shared across /history and /queue."""

    failures: int = 0


class ComfyUIClient:
    """Async HTTP client for the ComfyUI REST API.

    Attributes:
        _client: httpx.AsyncClient instance with base URL and timeout.

    Example:
        >>> client = ComfyUIClient()
        >>> prompt_id = await client.submit(workflow)
        >>> outputs = await client.wait(prompt_id)
        >>> data = await client.download(filename="foo.mp4", subfolder="")
        >>> await client.aclose()
    """

    def __init__(
        self,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
        on_transport_error: Callable[[Exception], Awaitable[None]] | None = None,
    ) -> None:
        """Initialize ComfyUIClient with httpx.AsyncClient.

        Args:
            base_url: ComfyUI base URL. Defaults to the COMFYUI_URL env var,
                falling back to http://localhost:8188.
            transport: Optional httpx transport override. Exists only so
                tests can inject httpx.MockTransport — production code
                should never set this.
            max_consecutive_failures: Budget of back-to-back transport
                failures / 502-503-504 responses tolerated while polling
                ``/history`` and ``/queue`` before ``ComfyUITransportError``.
                Any success resets the count.
            on_transport_error: Optional async hook called on every retried
                polling failure (intended for ``SSHTunnel.ensure()``). An
                exception raised by the hook is logged and does not abort
                the poll.
        """
        self._client = httpx.AsyncClient(
            base_url=base_url or _comfy_base_url(),
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=10.0),
            transport=transport,
        )
        self._max_failures = max_consecutive_failures
        self._on_transport_error = on_transport_error
        self._endpoint_id = endpoint_id(str(self._client.base_url))
        # Session-level cache: (endpoint_id, sha256_prefix, subfolder) -> server reference.
        # Keyed by endpoint so a reference learned from one pod is never
        # trusted on another (a replaced pod has an empty input/ directory).
        self._upload_cache: dict[tuple[str, str, str], str] = {}
        # (endpoint_id, server reference) -> (local path, subfolder). Survives
        # clear_upload_cache() so a stale LoadImage reference can be re-uploaded.
        self._ref_sources: dict[tuple[str, str], tuple[Path, str]] = {}

    def clear_upload_cache(self) -> None:
        """Forget every cached upload reference (call after pod recovery/replacement)."""
        self._upload_cache.clear()

    def retarget(self, base_url: str) -> None:
        """Point this client at a different ComfyUI endpoint (pod replacement).

        The upload cache is keyed by endpoint, so entries learned from the
        old endpoint are never reused on the new one.
        """
        self._client.base_url = httpx.URL(base_url)
        self._endpoint_id = endpoint_id(base_url)

    async def system_stats(self) -> SystemStats:
        """Fetch ``GET /system_stats`` (VRAM and version info) as a typed result.

        Raises:
            httpx.HTTPStatusError: On a 4xx/5xx response.
            httpx.RequestError: On a network failure.
        """
        resp = await self._client.get("/system_stats")
        if resp.status_code >= 400:
            logger.error("comfy HTTP %d body=%s", resp.status_code, _truncate(resp.text))
        resp.raise_for_status()
        try:
            body = resp.json()
        except ValueError:
            return SystemStats()
        return parse_system_stats(body)

    async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
        """Submit a workflow, healing a stale upload cache at most once.

        ``client_id`` (optional, additive) lets a caller that persists its own correlation id
        BEFORE the POST send that same id to ComfyUI (stored in the history entry's
        ``extra_data.client_id``); omitted, a fresh uuid4 is generated as before.

        If ComfyUI rejects the graph because a LoadImage node references an
        image the server no longer has (pod replaced or cleaned), the upload
        cache is cleared, the missing images are re-uploaded from their known
        local paths and the submit is retried exactly ONCE. This is the only
        exception to "node_errors means fail fast". See ``_submit_once`` for
        the full contract.
        """
        try:
            return await self._submit_once(workflow, client_id=client_id)
        except ComfyUISubmitError as err:
            missing = err.missing_image_nodes()
            if not missing:
                raise
            healed = await self._heal_missing_images(workflow, missing)
            if healed is None:
                raise
            logger.warning(
                "comfy stale upload cache: re-uploaded %d image(s), retrying submit once",
                len(missing),
            )
            return await self._submit_once(healed, client_id=client_id)

    async def _heal_missing_images(
        self, workflow: dict[str, Any], node_ids: tuple[str, ...]
    ) -> dict[str, Any] | None:
        """Re-upload the images behind ``node_ids``; return a patched copy or None.

        Returns None when any reference is not one this client uploaded (it
        cannot be healed here, so the original error should surface).
        """
        self.clear_upload_cache()
        patched = dict(workflow)
        for node_id in node_ids:
            node = workflow.get(node_id)
            ref = node.get("inputs", {}).get("image") if isinstance(node, dict) else None
            source = self._ref_sources.get((self._endpoint_id, ref)) if ref else None
            if node is None or source is None:
                return None
            path, subfolder = source
            new_ref = await self.upload_image(path, subfolder)
            patched[node_id] = {**node, "inputs": {**node["inputs"], "image": new_ref}}
        return patched

    async def _submit_once(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
        """Submit a workflow graph for execution (single attempt).

        POSTs ``{"prompt": workflow, "client_id": <uuid4>}`` to ``/prompt``.
        ComfyUI can return HTTP 200 with an error body, so the response JSON
        is inspected for an ``error`` or ``node_errors`` key in addition to
        checking the status code. A submit is NEVER retried automatically
        (see the module docstring); a rejected workflow is never retried.

        Args:
            workflow: ComfyUI API-format workflow graph (node-id-keyed dict).

        Returns:
            The prompt_id assigned to this submission.

        Raises:
            ComfyUISubmitError: HTTP 400, or a 200 body with ``error`` /
                ``node_errors``; carries the parsed node errors.
            ComfyUISubmitOutcomeUnknownError: A transport error or HTTP
                502/503/504 means the job may or may not be queued.
            httpx.HTTPStatusError: Any other 4xx/5xx response.
        """
        client_id = client_id or str(uuid.uuid4())
        try:
            resp = await self._client.post(
                "/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            # No TCP connection was established, so the request body was never sent.
            logger.warning("comfy submit not sent: %s", type(e).__name__)
            raise ComfyUISubmitNotSentError(
                f"submit not sent ({type(e).__name__}): no connection to ComfyUI; nothing was "
                "queued, so retrying is safe"
            ) from e
        except httpx.TransportError as e:
            logger.warning("comfy submit outcome unknown: %s", type(e).__name__)
            raise ComfyUISubmitOutcomeUnknownError(
                f"submit outcome unknown ({type(e).__name__}); check /history and /queue "
                "before resubmitting"
            ) from e
        if resp.status_code in _RETRYABLE_STATUS:
            logger.warning("comfy submit outcome unknown: HTTP %d", resp.status_code)
            raise ComfyUISubmitOutcomeUnknownError(
                f"submit outcome unknown (HTTP {resp.status_code}); check /history and /queue "
                "before resubmitting"
            )
        if resp.status_code == 400:
            raise ComfyUISubmitError(_safe_node_errors(resp), 400)
        if resp.status_code >= 400:
            logger.error(
                "comfy submit failed: HTTP %d body=%s",
                resp.status_code,
                _truncate(resp.text),
            )
            resp.raise_for_status()
        data = resp.json()
        if data.get("error") or data.get("node_errors"):
            raise ComfyUISubmitError(parse_node_errors(data), resp.status_code)
        prompt_id: str = data["prompt_id"]
        return prompt_id

    async def _poll_get(
        self,
        path: str,
        *,
        state: _RetryState,
        deadline: float | None,
        interval_s: float,
        timeout_message: str,
    ) -> httpx.Response:
        """GET a polling endpoint, retrying transient failures.

        Retries ``httpx.TransportError`` and HTTP 502/503/504 only, bounded by
        ``deadline`` (monotonic) and the consecutive-failure budget. Any other
        response (including 4xx) is returned to the caller unretried. Each
        retry is logged at WARNING with attempt and elapsed time, never with a
        body.
        """
        started = time.monotonic()
        while True:
            error: Exception | None = None
            try:
                resp = await self._client.get(path)
            except httpx.TransportError as e:
                error = e
                reason = type(e).__name__
            else:
                if resp.status_code not in _RETRYABLE_STATUS:
                    state.failures = 0
                    return resp
                reason = f"HTTP {resp.status_code}"
            state.failures += 1
            logger.warning(
                "comfy poll retry path=%s attempt=%d/%d elapsed=%.1fs reason=%s",
                path.split("/")[1] if path.startswith("/") else path,
                state.failures,
                self._max_failures,
                time.monotonic() - started,
                reason,
            )
            if self._on_transport_error is not None and error is not None:
                try:
                    await self._on_transport_error(error)
                except Exception:
                    logger.exception("on_transport_error hook failed")
            if state.failures >= self._max_failures:
                raise ComfyUITransportError(
                    f"{state.failures} consecutive polling failures on {path.split('/')[1]} "
                    f"(last: {reason}); the job may still be running"
                ) from error
            if deadline is not None and time.monotonic() + interval_s > deadline:
                raise TimeoutError(timeout_message)
            await asyncio.sleep(interval_s)

    async def is_pending(
        self,
        prompt_id: str,
        *,
        poll_interval_s: float = 3.0,
        _state: _RetryState | None = None,
        _deadline: float | None = None,
        _timeout_message: str = "",
    ) -> bool:
        """Check whether a prompt_id is currently queued or running.

        Transient failures (transport errors, HTTP 502/503/504) are retried
        within the consecutive-failure budget; see ``_poll_get``.

        Args:
            prompt_id: The prompt_id to check.
            poll_interval_s: Seconds between retries of a failed request.

        Returns:
            True if prompt_id appears in either queue_running or
            queue_pending on GET /queue.

        Raises:
            ComfyUITransportError: Retry budget exhausted.
            httpx.HTTPStatusError: Non-retryable 4xx/5xx response.
        """
        resp = await self._poll_get(
            "/queue",
            state=_state or _RetryState(),
            deadline=_deadline,
            interval_s=poll_interval_s,
            timeout_message=_timeout_message or f"polling /queue for {prompt_id} timed out",
        )
        if resp.status_code >= 400:
            logger.error("comfy HTTP %d body=%s", resp.status_code, _truncate(resp.text))
        resp.raise_for_status()
        data = resp.json()
        for bucket in ("queue_running", "queue_pending"):
            for entry in data.get(bucket, []):
                # ComfyUI queue entries are [number, prompt_id, ...] lists.
                if len(entry) > 1 and entry[1] == prompt_id:
                    return True
        return False

    async def queue_snapshot(self) -> dict[str, Any]:
        """Return the raw ``GET /queue`` body (``queue_running`` / ``queue_pending`` lists)."""
        resp = await self._poll_get(
            "/queue",
            state=_RetryState(),
            deadline=None,
            interval_s=3.0,
            timeout_message="polling /queue timed out",
        )
        resp.raise_for_status()
        body = resp.json()
        return body if isinstance(body, dict) else {}

    async def history_snapshot(
        self, prompt_id: str | None = None, *, max_items: int = 200
    ) -> dict[str, Any]:
        """Return ``GET /history[/{prompt_id}]`` as a ``{prompt_id: entry}`` dict."""
        path = f"/history/{prompt_id}" if prompt_id else f"/history?max_items={int(max_items)}"
        resp = await self._poll_get(
            path,
            state=_RetryState(),
            deadline=None,
            interval_s=3.0,
            timeout_message="polling /history timed out",
        )
        resp.raise_for_status()
        body = resp.json()
        return body if isinstance(body, dict) else {}

    async def wait(
        self,
        prompt_id: str,
        timeout_s: float = 2400.0,
        poll_interval_s: float = 3.0,
    ) -> dict[str, Any]:
        """Poll until a submitted prompt completes and return its outputs.

        Polls ``GET /history/{prompt_id}`` every ``poll_interval_s``. If the
        prompt_id is absent from history, its presence in the queue is
        checked via ``is_pending``. If it is absent from both history and
        the queue, one more poll is attempted (to cover the race where a
        job just finished but hasn't been written to history yet) before
        raising.

        A history entry is interpreted via its ``status`` block
        (``{status_str, completed, messages: [[kind, payload], ...]}``):

        * an ``execution_error`` message (or ``status_str == "error"``) raises
          ``ComfyUIExecutionError``; ``execution_interrupted`` raises
          ``ComfyUIInterruptedError``;
        * ``completed`` true with non-empty outputs returns them;
        * ``completed`` true with EMPTY outputs (a fully cached rerun) raises
          ``ComfyUICachedNoOutputError``, never a silent empty success;
        * no ``status`` key at all (older servers): success only if outputs
          are non-empty, otherwise keep polling.

        Args:
            prompt_id: The prompt_id returned by ``submit``.
            timeout_s: Maximum time to wait, in seconds. Defaults to 2400s
                (40 minutes) — intentionally large because first-run weight
                downloads can take 20+ minutes with zero progress signal.
                Do not shrink this default.
            poll_interval_s: Seconds between polls.

        Returns:
            The ``outputs`` dict for this prompt_id from ComfyUI's history.

        Raises:
            ComfyUIExecutionError: The job failed inside a node.
            ComfyUIInterruptedError: The job was interrupted server-side.
            ComfyUICachedNoOutputError: Completed with no outputs.
            ComfyUIError: If the prompt vanishes from both queue and
                history (worker likely OOMed or the pod died).
            ComfyUITransportError: Too many consecutive polling failures.
            TimeoutError: If ``timeout_s`` elapses before completion
                (including while retrying a flaky tunnel).
            httpx.HTTPStatusError: A non-retryable 4xx/5xx response (never
                retried: for example a 400 or 404 means the request is wrong).
        """
        deadline = time.monotonic() + timeout_s
        missing_strikes = 0
        state = _RetryState()
        timeout_message = (
            f"prompt {prompt_id} did not complete within {timeout_s}s; it may still be "
            "running on the pod (resume by prompt_id rather than resubmitting)"
        )

        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(timeout_message)

            resp = await self._poll_get(
                f"/history/{prompt_id}",
                state=state,
                deadline=deadline,
                interval_s=poll_interval_s,
                timeout_message=timeout_message,
            )
            if resp.status_code >= 400:
                logger.error("comfy HTTP %d body=%s", resp.status_code, _truncate(resp.text))
            resp.raise_for_status()
            data = resp.json()

            entry = data.get(prompt_id)
            if isinstance(entry, dict):
                outputs = _interpret_history_entry(entry)
                if outputs is not None:
                    return outputs

            if await self.is_pending(
                prompt_id,
                poll_interval_s=poll_interval_s,
                _state=state,
                _deadline=deadline,
                _timeout_message=timeout_message,
            ):
                missing_strikes = 0
            else:
                missing_strikes += 1
                if missing_strikes >= 2:
                    raise ComfyUIError(
                        f"prompt {prompt_id} vanished from queue and history — "
                        "worker likely OOMed or pod died"
                    )

            await asyncio.sleep(poll_interval_s)

    async def download(self, filename: str, subfolder: str, type_: str = "output") -> bytes:
        """Download a generated output file's raw bytes.

        Caller owns the filesystem — this method does not write files.

        Args:
            filename: Output filename as reported by ComfyUI history.
            subfolder: Output subfolder as reported by ComfyUI history.
            type_: Output storage type ("output", "input", or "temp").

        Returns:
            Raw file bytes.

        Raises:
            httpx.HTTPStatusError: If the HTTP response status is 4xx or 5xx.
            httpx.RequestError: If the request fails (network error, timeout).
        """
        resp = await self._client.get(
            "/view",
            params={"filename": filename, "subfolder": subfolder, "type": type_},
        )
        resp.raise_for_status()
        return resp.content

    async def view_exists(self, filename: str, subfolder: str, type_: str = "output") -> bool:
        """True if ``/view`` serves the file; asks for 1 byte (``Range``) instead of the image."""
        resp = await self._client.get(
            "/view",
            params={"filename": filename, "subfolder": subfolder, "type": type_},
            headers={"Range": "bytes=0-0"},
        )
        if resp.status_code in (200, 206):
            return True
        if resp.status_code == 404:
            return False
        resp.raise_for_status()
        return False

    async def upload_image(self, path: Path, subfolder: str = "mw_poses") -> str:
        """Upload a local image so a LoadImage node can reference it server-side.

        Names are content-addressed: the target filename is derived from
        ``sha256(bytes)[:16]``, so the same file always maps to the same
        server name and two different files can never collide on a name.
        Before uploading, this probes ``GET /view`` for that name; if it
        already exists (HTTP 200), the upload is skipped and the existing
        reference is returned -- since names are content-addressed,
        ``overwrite=false`` is always correct (if the name exists, the
        bytes are identical by construction).

        Args:
            path: Local path to the image file to upload.
            subfolder: Subfolder under ComfyUI's input/ directory to
                upload into. Defaults to "mw_poses".

        Returns:
            The server-side reference string to hand to a LoadImage node's
            ``image`` input -- ``f"{subfolder}/{name}"`` when subfolder is
            non-empty, else bare ``name``. Built from the server-reported
            name/subfolder (upload response, or the /view probe target) so
            any server-side renaming is honored.

        Raises:
            FileNotFoundError: If ``path`` does not exist. Never wrapped;
                no placeholder file is created.
            httpx.HTTPStatusError: If the /view existence probe returns a
                status other than 200/404 (e.g. a 500 means a broken pod,
                not "file absent", and must surface), or if the upload
                request itself returns 4xx/5xx.
            httpx.RequestError: If a request fails (network error, timeout).
            ComfyUIError: If the upload responds HTTP 200 but the JSON body
                lacks a ``name`` key -- ComfyUI's "200 with an error body"
                quirk, same handling as submit().
        """
        data = await asyncio.to_thread(path.read_bytes)
        digest = hashlib.sha256(data).hexdigest()[:16]
        cache_key = (self._endpoint_id, digest, subfolder)
        if cache_key in self._upload_cache:
            return self._upload_cache[cache_key]
        name = f"mw_{digest}{path.suffix.lower()}"

        probe = await self._client.get(
            "/view",
            params={"filename": name, "subfolder": subfolder, "type": "input"},
        )
        if probe.status_code == 200:
            ref = f"{subfolder}/{name}" if subfolder else name
            self._remember_upload(cache_key, ref, path, subfolder)
            return ref
        if probe.status_code != 404:
            probe.raise_for_status()

        resp = await self._client.post(
            "/upload/image",
            files={"image": (name, data, "image/png")},
            data={"type": "input", "subfolder": subfolder, "overwrite": "false"},
        )
        resp.raise_for_status()
        body = resp.json()
        if "name" not in body:
            raise ComfyUIError(f"ComfyUI upload response missing 'name': {body}")

        uploaded_name: str = body["name"]
        uploaded_subfolder: str = body.get("subfolder", subfolder)
        ref = f"{uploaded_subfolder}/{uploaded_name}" if uploaded_subfolder else uploaded_name
        self._remember_upload(cache_key, ref, path, subfolder)
        return ref

    def _remember_upload(
        self, cache_key: tuple[str, str, str], ref: str, path: Path, subfolder: str
    ) -> None:
        self._upload_cache[cache_key] = ref
        self._ref_sources[(cache_key[0], ref)] = (path, subfolder)

    async def aclose(self) -> None:
        """Close the httpx client and clean up resources."""
        await self._client.aclose()
