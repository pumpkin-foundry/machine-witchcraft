"""Run-level recovery ladder and breaker (Inc 3, spec 3.3, TN-05, RL-02, PM-24)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from agent.comfy import ComfyUISubmitError
from agent.pod.sshexec import SSHExecProtocol, SSHTunnelProtocol

RecoveryAction = Literal[
    "none_submit_error",
    "tunnel_restored",
    "step1_free_memory",
    "step2_restart_comfy",
    "step3_replace_pod",
    "breaker_tripped",
]


@dataclass
class RunRecoveryBudget:
    """Per-run recovery breaker counted across replacement pods (PM-24)."""

    max_recoveries: int = 3
    max_pod_replacements: int = 1
    recoveries_used: int = 0
    pod_replacements_used: int = 0

    def can_recover(self) -> bool:
        return self.recoveries_used < self.max_recoveries

    def can_replace_pod(self) -> bool:
        return self.can_recover() and self.pod_replacements_used < self.max_pod_replacements

    def record_recovery(self) -> None:
        self.recoveries_used += 1

    def record_pod_replacement(self) -> None:
        self.recoveries_used += 1
        self.pod_replacements_used += 1


async def recover_transport_blip(tunnel: SSHTunnelProtocol) -> RecoveryAction:
    """Transport error during ``wait()``: ONLY ``SSHTunnel.ensure()`` (TN-05).

    Never calls ``/free`` or kills ComfyUI while ``queue_running`` may still be active.
    """
    await tunnel.ensure()
    return "tunnel_restored"


async def verify_and_kill_comfy_pid(ssh: SSHExecProtocol) -> bool:
    """Step 2 (RL-02): read ``/run/mw/comfy.pid``, verify ``/proc/<pid>/cmdline`` contains
    ``main.py``, and send ``kill -TERM <pid>``. Never kills an unverified PID (F7)."""
    try:
        pid_raw = (await ssh.read_file("/run/mw/comfy.pid")).decode("utf-8").strip()
    except FileNotFoundError:
        return False
    if not pid_raw.isdigit():
        return False

    try:
        cmdline_bytes = await ssh.read_file(f"/proc/{pid_raw}/cmdline")
    except FileNotFoundError:
        return False
    cmdline = cmdline_bytes.replace(b"\x00", b" ").decode("utf-8", errors="replace")
    if "main.py" not in cmdline:
        return False

    res = await ssh.run(["kill", "-TERM", pid_raw])
    return res.returncode == 0


async def execute_recovery_ladder(
    *,
    exc: Exception,
    budget: RunRecoveryBudget,
    ssh: SSHExecProtocol,
    free_memory_fn: Callable[[], Awaitable[bool]],
    health_check_fn: Callable[[], Awaitable[bool]],
    replace_pod_fn: Callable[[], Awaitable[bool]],
) -> RecoveryAction:
    """Run the 3-step recovery ladder for execution errors or failed health checks (spec 3.3)."""
    # RL-10: HTTP 400 submit validation errors never trigger pod/ComfyUI recovery.
    if isinstance(exc, ComfyUISubmitError):
        return "none_submit_error"

    if not budget.can_recover():
        return "breaker_tripped"

    # Check if supervisor already gave up (/run/mw/comfy.failed -> straight to Step 3).
    comfy_failed = False
    try:
        await ssh.read_file("/run/mw/comfy.failed")
        comfy_failed = True
    except FileNotFoundError:
        comfy_failed = False

    if not comfy_failed:
        # Step 1: POST /free {unload_models, free_memory} -> L2+L3
        if await free_memory_fn() and await health_check_fn():
            budget.record_recovery()
            return "step1_free_memory"

        # Step 2: verified PID kill -TERM -> supervisor restarts -> L2+L3
        if await verify_and_kill_comfy_pid(ssh) and await health_check_fn():
            budget.record_recovery()
            return "step2_restart_comfy"

    # Step 3: replace pod (at most once per run)
    if not budget.can_replace_pod():
        return "breaker_tripped"

    if await replace_pod_fn():
        budget.record_pod_replacement()
        return "step3_replace_pod"
    return "breaker_tripped"
