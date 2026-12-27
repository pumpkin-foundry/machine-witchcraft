"""Data models for PodManager, RunPodAPI, SSHExec, and D17 budget bounds (Inc 2, spec 3.2)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MANAGED_POD_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^mw-comfy-[0-9a-f]{8}$")


_IMAGE_PIN_RE: Final[re.Pattern[str]] = re.compile(
    r"^[a-z0-9][a-z0-9._/-]*(@sha256:[0-9a-f]{64}|:[0-9a-f]{7,40})$"
)


def validate_image_ref(ref: str) -> str:
    """Accept only an immutable pin: ``@sha256:<64 hex>`` or ``:<7-40 hex>`` (a git SHA tag).

    Rejects ``:latest``, ``:unpinned-placeholder``, floating tags and untagged refs: the pod
    that bills must run exactly the image that was reviewed.
    """
    if _IMAGE_PIN_RE.match(ref) is None:
        raise ValueError(
            "image_ref must be pinned by '@sha256:<64 hex>' or ':<7-40 hex sha>' "
            f"(never ':latest' or a placeholder), got {ref!r}"
        )
    return ref


class PodState(StrEnum):
    CREATING = "creating"
    BOOTING = "booting"
    READY = "ready"
    DEGRADED = "degraded"
    TERMINATING = "terminating"
    TERMINATED = "terminated"
    FAILED = "failed"


class GpuChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_type_id: str = Field(min_length=1)
    min_vram_gb: int = Field(default=48, ge=48)
    max_price_per_hr: float = Field(gt=0.0)


class PodConfig(BaseModel):
    """Tracked non-secret pod configuration (``configs/pod.json``, spec 3.2)."""

    model_config = ConfigDict(extra="forbid")

    image_ref: str = Field(min_length=1)
    network_volume_id: str = Field(min_length=1)
    datacenter_id: Literal["CA-MTL-1"] = "CA-MTL-1"
    gpu_preferences: list[GpuChoice] = Field(min_length=1)
    allowed_cuda_versions: list[str] = Field(
        default_factory=lambda: ["12.4", "12.6", "12.8", "13.0", "13.2"]
    )
    container_disk_gb: int = Field(default=40, ge=20)
    name_prefix: str = "mw-comfy"
    protected_pod_ids: frozenset[str] = frozenset()
    protected_volume_ids: frozenset[str] = frozenset({"hk9c7i87ke"})
    idle_timeout_s: int = Field(default=900, ge=300)
    session_cap_usd: float = Field(default=3.0, gt=0.0)
    boot_timeout_s: int = Field(default=900, ge=60)
    local_port: int = Field(default=8189, ge=1024, le=65535)
    ssh_key_path: Path = Path("~/.ssh/runpod_witchcraft")
    registry_auth_id: str = Field(min_length=1)
    image_status: Literal["provisional_old_watchdog", "provisional_unverified", "accepted"] = (
        "provisional_old_watchdog"
    )
    provisional_note: str | None = (
        None  # free-text caveat about the pinned image (not used by code)
    )

    @field_validator("image_ref")
    @classmethod
    def _require_immutable_pin(cls, v: str) -> str:
        return validate_image_ref(v)


class RemotePod(BaseModel):
    """Normalized RunPod pod descriptor returned by ``RunPodAPI``."""

    model_config = ConfigDict(extra="forbid")

    pod_id: str
    name: str
    desired_status: str
    image_ref: str = ""
    network_volume_id: str | None = None
    gpu_type_id: str | None = None  # API type id (e.g. 'NVIDIA A40'), NOT the display name
    gpu_display_name: str | None = None
    datacenter_id: str | None = None
    cost_per_hr: float | None = None
    public_ip: str | None = None
    ssh_port: int | None = None
    created_at: datetime | None = None
    billed_usd: float | None = None


class PodSession(BaseModel):
    """Local session state for one managed pod lifecycle."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=36, max_length=36)
    pod_name: str
    pod_id: str | None = None
    state: PodState = PodState.CREATING
    gpu_type_id: str | None = None
    price_per_hr: float | None = None
    cap_usd: float = Field(gt=0.0)
    deadline_epoch: int
    created_at_api: datetime | None = None
    ended_at: datetime | None = None
    end_reason: str | None = None
    ended_at_source: Literal["down", "reap", "api_reconcile", "watchdog_reported"] | None = None
    billed_usd: float | None = None
    public_ip: str | None = None
    ssh_port: int | None = None


@dataclass(frozen=True)
class ExecResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class OutputRef:
    filename: str
    subfolder: str = ""
    type: str = "output"


def compute_deadline_epoch(
    *,
    now_epoch: float,
    cap_usd: float,
    gpu_choices: list[GpuChoice],
) -> int:
    """D17 absolute deadline computed from worst-case GPU price (never circular, spec 3.2)."""
    if not gpu_choices:
        raise ValueError("gpu_choices must be non-empty")
    worst_price = max(c.max_price_per_hr for c in gpu_choices)
    if worst_price <= 0.0:
        raise ValueError("max_price_per_hr must be > 0")
    max_seconds = math.floor((cap_usd / worst_price) * 3600.0)
    return int(math.floor(now_epoch)) + max_seconds


def is_managed_pod_name(name: str) -> bool:
    """Return True iff ``name`` matches ``^mw-comfy-[0-9a-f]{8}$``."""
    return MANAGED_POD_NAME_RE.match(name) is not None


def utc_now() -> datetime:
    return datetime.now(UTC)
