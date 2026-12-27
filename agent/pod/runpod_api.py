"""RunPod GraphQL API protocol and httpx implementation (Inc 2, verified via Checks A/E/F).

Live CPU-pod verification (Check A/F) proved:
  - ``rest.runpod.io`` does not resolve in DNS; RunPod's live endpoint is
    ``https://api.runpod.io/graphql``.
  - The pod's built-in ``RUNPOD_API_KEY`` can both query its own ``costPerHr``
    and self-terminate via ``podTerminate``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from agent.pod.models import RemotePod

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"


class RunPodAPIError(RuntimeError):
    """Sanitized RunPod API failure.

    The message only ever carries the exception TYPE and HTTP status (never a URL, header,
    request body or the API key), so it is safe for logs, jsonl records and markers (PM-29).
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        unknown_field: str | None = None,
        definitive: bool = False,
    ) -> None:
        super().__init__(message)
        # True only when the server clearly PROCESSED AND REJECTED the request (HTTP 4xx or a
        # GraphQL ``errors`` body): nothing was created. Timeouts, transport errors and 5xx are
        # ambiguous: the request may have been committed.
        self.definitive = definitive
        self.status_code = status_code
        self.unknown_field = unknown_field  # "Type.field" when GraphQL validation rejected a field


class NoCapacityError(RunPodAPIError):
    """RunPod has no instances for the requested GPU type (nothing was created)."""

    def __init__(self, message: str, *, tried: Sequence[str] = ()) -> None:
        super().__init__(message, definitive=True)
        self.tried = list(tried)


_NO_CAPACITY_RE = re.compile(
    r"no longer any instances|no instances? available|not enough .*(gpu|capacity)|out of stock",
    re.IGNORECASE,
)
_UNKNOWN_FIELD_RE = re.compile(r'Cannot query field "(\w+)" on type "(\w+)"')


def safe_error_summary(exc: BaseException) -> str:
    """Return ``<ExceptionType>[ http=<status>]`` for any exception; never the message text."""
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    return type(exc).__name__ + (f" http={status}" if isinstance(status, int) else "")


class RunPodAPI(Protocol):
    async def list_pods(self) -> list[RemotePod]: ...
    async def get_pod(self, pod_id: str) -> RemotePod | None: ...
    async def create_pod(
        self,
        *,
        name: str,
        image_name: str,
        gpu_type_ids: Sequence[str],
        datacenter_ids: Sequence[str],
        network_volume_id: str,
        registry_auth_id: str,
        container_disk_gb: int,
        ports: Sequence[str],
        env: Mapping[str, str],
        allowed_cuda_versions: Sequence[str] | None = None,
    ) -> RemotePod: ...
    async def terminate_pod(self, pod_id: str) -> None: ...


def _parse_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def parse_remote_pod(data: Mapping[str, Any]) -> RemotePod:
    """Parse a RunPod GraphQL pod object (verified in Check A)."""
    public_ip: str | None = str(data["publicIp"]) if data.get("publicIp") else None
    ssh_port: int | None = None

    runtime = data.get("runtime")
    if isinstance(runtime, dict):
        ports = runtime.get("ports")
        if isinstance(ports, list):
            for entry in ports:
                if (
                    isinstance(entry, dict)
                    and entry.get("privatePort") == 22
                    and entry.get("publicPort")
                ):
                    ssh_port = int(entry["publicPort"])
                    if entry.get("ip"):
                        public_ip = str(entry["ip"])
                    break

    machine = data.get("machine")
    gpu_type_id: str | None = str(data["gpuTypeId"]) if data.get("gpuTypeId") else None
    gpu_display: str | None = None
    dc_id: str | None = str(data["dataCenterId"]) if data.get("dataCenterId") else None
    if isinstance(machine, dict):
        # The TYPE id is authoritative for price/ceiling matching. The display name
        # ('RTX A6000') differs from the type id ('NVIDIA RTX A6000') and must never be
        # used as a stand-in.
        if not gpu_type_id and machine.get("gpuTypeId"):
            gpu_type_id = str(machine["gpuTypeId"])
        if machine.get("gpuDisplayName"):
            gpu_display = str(machine["gpuDisplayName"])
        if not dc_id and machine.get("dataCenterId"):
            dc_id = str(machine["dataCenterId"])

    cost_raw = data.get("costPerHr")
    return RemotePod(
        pod_id=str(data["id"]),
        name=str(data.get("name") or ""),
        desired_status=str(data.get("desiredStatus") or "UNKNOWN"),
        image_ref=str(data.get("imageName") or ""),
        network_volume_id=str(data["networkVolumeId"]) if data.get("networkVolumeId") else None,
        gpu_type_id=gpu_type_id,
        gpu_display_name=gpu_display,
        datacenter_id=dc_id,
        cost_per_hr=float(cost_raw) if cost_raw is not None else None,
        public_ip=public_ip,
        ssh_port=ssh_port,
        created_at=_parse_dt(data.get("createdAt")),  # NOT lastStartedAt: billing anchor
        billed_usd=None,
    )


# Pod fields. The ones in _OPTIONAL_FIELDS have NOT been verified live through this client
# (only id/name/desiredStatus/imageName/networkVolumeId/costPerHr/lastStartedAt/machine/runtime
# were). If RunPod's schema rejects one ("Cannot query field"), it is dropped and the operation
# retried; callers then see None and fail closed (never guess).
_OPTIONAL_FIELDS: tuple[str, ...] = ("Pod.createdAt", "Pod.gpuTypeId", "Machine.gpuTypeId")


def _pod_fields(optional: Sequence[str]) -> str:
    pod_extra = " ".join(f.split(".", 1)[1] for f in optional if f.startswith("Pod."))
    machine_extra = " ".join(f.split(".", 1)[1] for f in optional if f.startswith("Machine."))
    return (
        "id name desiredStatus imageName networkVolumeId costPerHr lastStartedAt "
        f"{pod_extra} "
        f"machine {{ gpuDisplayName dataCenterId {machine_extra} }} "
        "runtime { ports { ip privatePort publicPort type } }"
    )


def _error_messages(errors: Any) -> str:
    """Only the ``message`` strings of a GraphQL ``errors`` array (bounded length)."""
    msgs: list[str] = []
    if isinstance(errors, list):
        for err in errors[:5]:
            msgs.append(str(err.get("message", "")) if isinstance(err, dict) else str(err))
    else:
        msgs.append(str(errors))
    return "; ".join(msgs)[:300]


class HttpxRunPodAPI:
    """Async httpx client for the RunPod GraphQL API (``https://api.runpod.io/graphql``)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = RUNPOD_GRAPHQL_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("RUNPOD_API_KEY", "")
        if not key:
            raise ValueError("RUNPOD_API_KEY is required")
        self._api_key = key
        self._optional: list[str] = list(_OPTIONAL_FIELDS)
        self._base_url = base_url.rstrip("/")
        self._client = client

    async def _graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query}
        if variables is not None:
            payload["variables"] = variables
        owns = self._client is None
        http = self._client if self._client is not None else httpx.AsyncClient(timeout=30.0)
        try:
            try:
                resp = await http.post(
                    self._base_url,
                    json=payload,
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": "machine-witchcraft",
                        "Authorization": f"Bearer {self._api_key}",
                    },
                )
            except httpx.TransportError as exc:
                # Re-raise sanitized: type only; keeps the cause out of the traceback chain.
                raise RunPodAPIError(f"RunPod transport error: {type(exc).__name__}") from None
            if resp.status_code >= 400:
                raise RunPodAPIError(
                    f"RunPod API HTTP {resp.status_code}",
                    status_code=resp.status_code,
                    definitive=resp.status_code < 500,
                )
            try:
                body = resp.json()
            except ValueError:
                raise RunPodAPIError("RunPod API returned non-JSON body") from None
            if not isinstance(body, dict):
                raise RunPodAPIError("RunPod GraphQL returned non-object JSON")
            if body.get("errors"):
                text = self._scrub(_error_messages(body["errors"]))
                unknown = _UNKNOWN_FIELD_RE.search(text)
                if unknown:
                    raise RunPodAPIError(
                        "RunPod GraphQL error: " + text,
                        unknown_field=f"{unknown.group(2)}.{unknown.group(1)}",
                        definitive=True,
                    )
                raise RunPodAPIError("RunPod GraphQL error: " + text, definitive=True)
            data = body.get("data")
            return data if isinstance(data, dict) else {}
        finally:
            if owns:
                await http.aclose()

    def _scrub(self, text: str) -> str:
        return text.replace(self._api_key, "***")

    async def _pod_op(
        self, build: Callable[[str], tuple[str, dict[str, Any] | None]]
    ) -> dict[str, Any]:
        """Run an operation selecting pod fields; drop optional fields the schema rejects.

        A GraphQL validation error rejects the WHOLE operation before execution, so retrying
        without the offending field can never duplicate a mutation.
        """
        for _ in range(len(_OPTIONAL_FIELDS) + 1):
            query, variables = build(_pod_fields(self._optional))
            try:
                return await self._graphql(query, variables)
            except RunPodAPIError as exc:
                if exc.unknown_field in self._optional:
                    self._optional.remove(exc.unknown_field)
                    continue
                raise
        raise RunPodAPIError("RunPod pod query kept failing field validation")

    async def list_pods(self) -> list[RemotePod]:
        data = await self._pod_op(lambda f: (f"query {{ myself {{ pods {{ {f} }} }} }}", None))
        myself = data.get("myself")
        pods = myself.get("pods") if isinstance(myself, dict) else []
        if not isinstance(pods, list):
            return []
        return [parse_remote_pod(p) for p in pods if isinstance(p, dict)]

    async def get_pod(self, pod_id: str) -> RemotePod | None:
        data = await self._pod_op(
            lambda f: (
                f"query($input: PodFilter!) {{ pod(input: $input) {{ {f} }} }}",
                {"input": {"podId": pod_id}},
            )
        )
        pod = data.get("pod")
        return parse_remote_pod(pod) if isinstance(pod, dict) else None

    async def create_pod(
        self,
        *,
        name: str,
        image_name: str,
        gpu_type_ids: Sequence[str],
        datacenter_ids: Sequence[str],
        network_volume_id: str,
        registry_auth_id: str,
        container_disk_gb: int,
        ports: Sequence[str],
        env: Mapping[str, str],
        allowed_cuda_versions: Sequence[str] | None = None,
    ) -> RemotePod:
        if not gpu_type_ids:
            raise ValueError("create_pod requires a gpu type id")
        gpu_type_id = gpu_type_ids[0]
        dc_id = datacenter_ids[0] if datacenter_ids else "CA-MTL-1"
        env_list = [{"key": k, "value": v} for k, v in env.items()]
        variables: dict[str, Any] = {
            "input": {
                "cloudType": "SECURE",
                "gpuCount": 1,
                "volumeInGb": 0,
                "containerDiskInGb": container_disk_gb,
                "gpuTypeId": gpu_type_id,
                "dataCenterId": dc_id,
                "networkVolumeId": network_volume_id,
                "volumeMountPath": "/workspace",
                "name": name,
                "imageName": image_name,
                "containerRegistryAuthId": registry_auth_id,
                "ports": ",".join(ports),
                "env": env_list,
            }
        }
        if allowed_cuda_versions:
            variables["input"]["allowedCudaVersions"] = list(allowed_cuda_versions)
        try:
            data = await self._pod_op(
                lambda f: (
                    "mutation($input: PodFindAndDeployOnDemandInput!) { "
                    f"podFindAndDeployOnDemand(input: $input) {{ {f} }} }}",
                    variables,
                )
            )
        except RunPodAPIError as exc:
            if exc.status_code is None and _NO_CAPACITY_RE.search(str(exc)):
                raise NoCapacityError(str(exc), tried=[gpu_type_id]) from None
            raise
        pod = data.get("podFindAndDeployOnDemand")
        if not isinstance(pod, dict):
            raise NoCapacityError(
                "RunPod create_pod returned no pod (no capacity?)", tried=[gpu_type_id]
            )
        return parse_remote_pod(pod)

    async def terminate_pod(self, pod_id: str) -> None:
        await self._graphql(
            "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
            {"input": {"podId": pod_id}},
        )
