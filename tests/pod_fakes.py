"""Shared fakes for pod tests: a scripted RunPod GraphQL server (httpx.MockTransport)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx

from agent.pod.models import RemotePod
from agent.pod.runpod_api import NoCapacityError, RunPodAPIError


def gpu_pod_json(
    pod_id: str = "gpupod000001",
    *,
    name: str = "mw-comfy-0123abcd",
    status: str = "RUNNING",
    cost: float = 0.44,
    gpu_type_id: str = "NVIDIA A40",
    image: str = "ghcr.io/rachitgoel89/mw-comfy:abc1234",
    volume: str = "m4st8dtubr",
    created_at: str | None = "2026-12-14T16:40:16.295Z",
    ssh: bool = True,
) -> dict[str, Any]:
    """Realistic GPU-pod GraphQL object (the shape ``_POD_FIELDS`` asks for)."""
    return {
        "id": pod_id,
        "name": name,
        "desiredStatus": status,
        "imageName": image,
        "networkVolumeId": volume,
        "costPerHr": cost,
        "createdAt": created_at,
        "lastStartedAt": created_at,
        "gpuTypeId": gpu_type_id,
        "machine": {
            "gpuDisplayName": gpu_type_id.removeprefix("NVIDIA "),
            "dataCenterId": "CA-MTL-1",
        },
        "runtime": {
            "ports": [
                {"ip": "38.80.152.147", "privatePort": 22, "publicPort": 47257, "type": "tcp"}
            ]
        }
        if ssh
        else None,
    }


class GraphQLServer:
    """Routes GraphQL operations to scripted behaviour; records every request."""

    def __init__(self) -> None:
        self.pods: dict[str, dict[str, Any]] = {}
        self.requests: list[httpx.Request] = []
        self.terminated: list[str] = []
        self.created: list[dict[str, Any]] = []
        self.terminate_status = 200
        self.terminate_failures_left = 0
        self.pod_query_fail: Callable[[int], bool] = lambda n: False
        self.pod_queries = 0
        self.create_behavior: Callable[[dict[str, Any], GraphQLServer], httpx.Response | None] = (
            lambda inp, srv: None
        )
        self.next_pod_json: Callable[[dict[str, Any]], dict[str, Any]] = lambda inp: gpu_pod_json(
            pod_id=f"gpupod{len(self.pods) + 1:06d}", name=inp["name"], gpu_type_id=inp["gpuTypeId"]
        )

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    @staticmethod
    def _ok(data: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, json={"data": data})

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        payload = json.loads(request.content)
        query: str = payload["query"]
        variables: dict[str, Any] = payload.get("variables") or {}
        if "podFindAndDeployOnDemand" in query:
            inp = variables["input"]
            self.created.append(inp)
            custom = self.create_behavior(inp, self)
            if custom is not None:
                return custom
            pod = self.next_pod_json(inp)
            self.pods[pod["id"]] = pod
            return self._ok({"podFindAndDeployOnDemand": pod})
        if "podTerminate" in query:
            pod_id = variables["input"]["podId"]
            if self.terminate_failures_left > 0:
                self.terminate_failures_left -= 1
                return httpx.Response(self.terminate_status, json={"error": "upstream"})
            if self.terminate_status != 200:
                return httpx.Response(self.terminate_status, json={"error": "upstream"})
            self.terminated.append(pod_id)
            self.pods.pop(pod_id, None)
            return self._ok({"podTerminate": None})
        if "myself" in query:
            return self._ok({"myself": {"pods": list(self.pods.values())}})
        if "pod(input" in query:
            self.pod_queries += 1
            if self.pod_query_fail(self.pod_queries):
                return httpx.Response(502, text="Bad Gateway")
            pod_id = variables["input"]["podId"]
            return self._ok({"pod": self.pods.get(pod_id)})
        return httpx.Response(400, json={"errors": [{"message": "unknown op"}]})


class Interrupted(BaseException):  # noqa: N818 - stands in for KeyboardInterrupt in tests
    """A non-Exception BaseException (like Ctrl-C) that is safe to raise inside a test loop."""


class FakeClock:
    """Monotonic fake clock: ``sleep`` advances time instantly."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.001)
        await asyncio.sleep(0)


class FaultyAPI:
    """In-memory RunPod fake that can fail on get_pod / create / terminate / list."""

    def __init__(self) -> None:
        self.pods: dict[str, RemotePod] = {}
        self.calls: list[str] = []
        self.create_calls = 0
        self.get_pod_exc: Callable[[int], BaseException | None] = lambda n: None
        self.get_pod_n = 0
        self.get_pod_gate: asyncio.Event | None = None
        self.create_exc_after_create: BaseException | None = None
        self.create_exc_before_create: BaseException | None = None
        self.terminate_exc: Callable[[int], BaseException | None] = lambda n: None
        self.terminate_n = 0
        self.terminate_gate: asyncio.Event | None = None
        self.terminate_noop = False  # accepted but pod stays (never disappears)
        self.list_exc: BaseException | None = None
        self.on_terminate: Callable[[str], None] | None = None
        self.cost = 0.44
        self.cost_by_gpu: dict[str, float] = {}
        self.capacity: set[str] | None = None  # None = every GPU has capacity
        self.report_gpu: str | None | bool = True  # True=echo requested; None=hide; str=override
        self.hide_cost = False
        self.hide_created_at = False
        self.running = True
        self.create_log: list[str] = []
        self.clock: FakeClock | None = None  # enables delayed visibility
        self.visible_after_s = 0.0  # a created pod only shows in list_pods after this long
        self.create_gate: asyncio.Event | None = None  # blocks create_pod "in flight"
        self.commit_on_cancel = False  # cancelled in-flight create still commits server-side
        self.twin_on_create = False  # create also leaves a same-named twin pod behind
        self._pending: list[tuple[float, RemotePod]] = []
        self.get_pod_none_after: int | None = None  # get_pod returns None from this call on

    def _promote_pending(self) -> None:
        now = self.clock.now if self.clock is not None else 0.0
        for item in list(self._pending):
            if item[0] <= now:
                self.pods[item[1].pod_id] = item[1]
                self._pending.remove(item)

    async def list_pods(self) -> list[RemotePod]:
        self.calls.append("list")
        self._promote_pending()
        if self.list_exc is not None and self.create_calls > 0:
            raise self.list_exc
        return list(self.pods.values())

    async def get_pod(self, pod_id: str) -> RemotePod | None:
        self.calls.append("get")
        self.get_pod_n += 1
        self._promote_pending()
        if self.get_pod_none_after is not None and self.get_pod_n >= self.get_pod_none_after:
            return None
        if self.get_pod_gate is not None:
            gate, self.get_pod_gate = self.get_pod_gate, None  # only the first call blocks
            await gate.wait()
        exc = self.get_pod_exc(self.get_pod_n)
        if exc is not None:
            raise exc
        return self.pods.get(pod_id)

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
        self.calls.append("create")
        self.create_calls += 1
        self.create_log.append(gpu_type_ids[0])
        if self.create_exc_before_create is not None:
            raise self.create_exc_before_create
        if self.create_gate is not None:
            gate, self.create_gate = self.create_gate, None
            try:
                await gate.wait()
            except asyncio.CancelledError:
                if self.commit_on_cancel:
                    self._commit(name, image_name, gpu_type_ids, datacenter_ids, network_volume_id)
                raise
        if self.capacity is not None and gpu_type_ids[0] not in self.capacity:
            raise NoCapacityError("no longer any instances available", tried=[gpu_type_ids[0]])
        pod = self._commit(name, image_name, gpu_type_ids, datacenter_ids, network_volume_id)
        if self.twin_on_create:
            twin = pod.model_copy(update={"pod_id": "twin_1"})
            self.pods[twin.pod_id] = twin
        if self.create_exc_after_create is not None:
            raise self.create_exc_after_create
        return pod

    def _commit(
        self,
        name: str,
        image_name: str,
        gpu_type_ids: Sequence[str],
        datacenter_ids: Sequence[str],
        network_volume_id: str,
    ) -> RemotePod:
        gpu: str | None = gpu_type_ids[0] if self.report_gpu is True else None
        if isinstance(self.report_gpu, str):
            gpu = self.report_gpu
        pod = RemotePod(
            pod_id=f"pod_{self.create_calls}",
            name=name,
            desired_status="RUNNING" if self.running else "CREATED",
            image_ref=image_name,
            network_volume_id=network_volume_id,
            gpu_type_id=gpu,
            datacenter_id=datacenter_ids[0],
            cost_per_hr=None
            if self.hide_cost
            else self.cost_by_gpu.get(gpu_type_ids[0], self.cost),
            public_ip="1.2.3.4" if self.running else None,
            ssh_port=22022 if self.running else None,
            created_at=None if self.hide_created_at else datetime.now(UTC),
        )
        if self.visible_after_s > 0 and self.clock is not None:
            self._pending.append((self.clock.now + self.visible_after_s, pod))
        else:
            self.pods[pod.pod_id] = pod
        return pod

    async def terminate_pod(self, pod_id: str) -> None:
        self.calls.append("terminate")
        self.terminate_n += 1
        if self.on_terminate is not None:
            self.on_terminate(pod_id)
        if self.terminate_gate is not None:
            await self.terminate_gate.wait()
        exc = self.terminate_exc(self.terminate_n)
        if exc is not None:
            raise exc
        if not self.terminate_noop:
            self.pods.pop(pod_id, None)


def http_error(status: int) -> RunPodAPIError:
    return RunPodAPIError(f"RunPod API HTTP {status}", status_code=status)
