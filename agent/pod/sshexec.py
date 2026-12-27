"""Direct TCP SSH execution and local port-forward tunnel (Inc 2, spec 3.2).

Uses ``StrictHostKeyChecking=accept-new`` with a PER-SESSION ``known_hosts``
file (``$MW_STATE_DIR/known_hosts/<session_id>``) so disposable pods never
pollute ``~/.ssh/known_hosts`` while still rejecting mid-session host-key swaps.
Remote commands are always constructed via ``shlex.join(argv)`` — never raw
shell strings interpolated from untrusted data.
"""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from agent.pod.models import ExecResult

# SSH sessions get a fresh environment without /opt/venv/bin on PATH (confirmed on a real pod),
# so remote helpers always name the venv interpreter explicitly.
REMOTE_PYTHON = "/opt/venv/bin/python3"


class RemoteCommandError(RuntimeError):
    """A remote command exited non-zero (never mistaken for an empty result)."""


class SSHExecProtocol(Protocol):
    async def run(self, argv: Sequence[str], *, timeout_s: float = 30.0) -> ExecResult: ...
    async def read_file(self, path: str) -> bytes: ...
    async def ls_glob(self, pattern: str) -> list[str]: ...


class SSHExec:
    """One-shot remote command runner over direct TCP SSH."""

    def __init__(
        self,
        host: str,
        port: int,
        key: Path,
        known_hosts: Path,
        *,
        user: str = "root",
    ) -> None:
        self.host = host
        self.port = port
        self.key = key.expanduser()
        self.known_hosts = known_hosts
        self.user = user

    def _base_ssh_argv(self) -> list[str]:
        self.known_hosts.parent.mkdir(parents=True, exist_ok=True)
        return [
            "ssh",
            "-i",
            str(self.key),
            "-p",
            str(self.port),
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self.known_hosts}",
            "-o",
            "ConnectTimeout=10",
            f"{self.user}@{self.host}",
        ]

    async def run(self, argv: Sequence[str], *, timeout_s: float = 30.0) -> ExecResult:
        if not argv:
            raise ValueError("SSHExec.run() requires non-empty argv")
        cmd = [*self._base_ssh_argv(), shlex.join(argv)]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise
        return ExecResult(
            returncode=proc.returncode if proc.returncode is not None else -1,
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
        )

    async def read_file(self, path: str) -> bytes:
        res = await self.run(["cat", "--", path])
        if res.returncode != 0:
            raise FileNotFoundError(f"remote read_file({path!r}) failed: {res.stderr.strip()}")
        return res.stdout.encode("utf-8")

    async def ls_glob(self, pattern: str) -> list[str]:
        # Run a tiny python one-liner via argv (no shell glob injection).
        res = await self.run(
            [
                REMOTE_PYTHON,
                "-c",
                "import glob, sys; print('\\n'.join(sorted(glob.glob(sys.argv[1]))))",
                pattern,
            ]
        )
        if res.returncode != 0:
            raise RemoteCommandError(
                f"remote ls_glob({pattern!r}) failed rc={res.returncode}: {res.stderr.strip()[:200]}"
            )
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]


class SSHTunnelProtocol(Protocol):
    local_port: int

    async def ensure(self) -> None: ...
    async def close(self) -> None: ...


class SSHTunnel:
    """Managed ``ssh -N -L`` tunnel to ``127.0.0.1:8188`` on the pod."""

    def __init__(
        self,
        host: str,
        port: int,
        key: Path,
        known_hosts: Path,
        *,
        local_port: int = 8189,
        remote_port: int = 8188,
        user: str = "root",
    ) -> None:
        self.host = host
        self.port = port
        self.key = key.expanduser()
        self.known_hosts = known_hosts
        self.local_port = local_port
        self.remote_port = remote_port
        self.user = user
        self._proc: asyncio.subprocess.Process | None = None

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def ensure(self) -> None:
        """Start the SSH tunnel if not already running; restart if dead."""
        if self.is_alive:
            return
        self.known_hosts.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ssh",
            "-i",
            str(self.key),
            "-p",
            str(self.port),
            "-N",
            "-L",
            f"127.0.0.1:{self.local_port}:127.0.0.1:{self.remote_port}",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self.known_hosts}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            f"{self.user}@{self.host}",
        ]
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )

    async def close(self) -> None:
        """Terminate ONLY the tunnel process we spawned (F7)."""
        if self._proc is None:
            return
        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None
