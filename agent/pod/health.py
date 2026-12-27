"""L1 (TCP), L2 (/system_stats), and L3 (/object_info node classes) health probes (Inc 3)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from agent.pod.sshexec import REMOTE_PYTHON, SSHExecProtocol


class ComfyStatsClient(Protocol):
    async def system_stats(self) -> dict[str, Any]: ...


async def check_l1_tcp(host: str, port: int, *, timeout_s: float = 3.0) -> bool:
    """L1 health: local tunnel or remote TCP port accepts connections."""
    try:
        _reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout_s
        )
    except OSError:
        return False
    except TimeoutError:
        return False
    writer.close()
    await writer.wait_closed()
    return True


async def check_l2_system_stats(client: ComfyStatsClient) -> dict[str, Any] | None:
    """L2 health: ComfyUI ``/system_stats`` returns a JSON object."""
    try:
        stats = await client.system_stats()
    except Exception:  # noqa: BLE001
        return None
    return stats if isinstance(stats, dict) else None


def check_l3_required_nodes(
    object_info: Mapping[str, Any],
    required_classes: Collection[str],
) -> list[str]:
    """L3 health: return sorted list of missing ComfyUI node classes (empty == healthy)."""
    return sorted(cls for cls in required_classes if cls not in object_info)


WATCHDOG_INTERVAL_S = 30.0
_WATCHDOG_PROBE = (
    "import json, os, time\n"
    "d = '/run/mw'\n"
    "try:\n"
    "    age = time.time() - int(open(d + '/watchdog.heartbeat').read().strip())\n"
    "except (OSError, ValueError):\n"
    "    age = None\n"
    "print(json.dumps({'age_s': age, "
    "'key_forbidden': os.path.exists(d + '/WATCHDOG_KEY_FORBIDDEN')}))\n"
)


@dataclass(frozen=True)
class WatchdogHealth:
    healthy: bool
    age_s: float | None
    key_forbidden: bool
    detail: str


async def check_watchdog(
    ssh: SSHExecProtocol, *, interval_s: float = WATCHDOG_INTERVAL_S
) -> WatchdogHealth:
    """Host-side view of the in-pod watchdog (PM-19): heartbeat age + KEY_FORBIDDEN marker.

    The age is computed ON THE POD (its own clock), so Mac/pod clock skew cannot fake staleness.
    Unhealthy when the heartbeat is missing or older than 3x the poll interval, or when the
    ``WATCHDOG_KEY_FORBIDDEN`` marker exists (the watchdog cannot terminate the pod).
    Never raises: SSH/parse failures are reported as unhealthy.
    """
    try:
        res = await ssh.run([REMOTE_PYTHON, "-c", _WATCHDOG_PROBE], timeout_s=20.0)
    except Exception as exc:  # noqa: BLE001 - any transport failure means "cannot verify"
        return WatchdogHealth(False, None, False, f"probe failed: {type(exc).__name__}")
    if res.returncode != 0:
        return WatchdogHealth(False, None, False, f"probe failed rc={res.returncode}")
    try:
        parsed = json.loads(res.stdout)
        age_raw = parsed["age_s"]
        age = None if age_raw is None else float(age_raw)
        forbidden = bool(parsed["key_forbidden"])
    except ValueError, KeyError, TypeError:
        return WatchdogHealth(False, None, False, "probe output unparseable")
    problems: list[str] = []
    if forbidden:
        problems.append("WATCHDOG_KEY_FORBIDDEN present: watchdog cannot terminate this pod")
    if age is None:
        problems.append("no heartbeat file: watchdog not running")
    elif age > 3 * interval_s:
        problems.append(f"heartbeat stale ({age:.0f}s > {3 * interval_s:.0f}s)")
    if problems:
        return WatchdogHealth(False, age, forbidden, "; ".join(problems))
    return WatchdogHealth(True, age, forbidden, "ok")
