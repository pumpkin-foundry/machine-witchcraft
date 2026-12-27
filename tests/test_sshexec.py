"""SSHExec: explicit venv python, and remote failures are errors (never an empty result)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from agent.pod import ExecResult, PodSession, SSHExec
from agent.pod.manager import PodManager
from agent.pod.sshexec import REMOTE_PYTHON, RemoteCommandError


class _ScriptedSSH(SSHExec):
    def __init__(self, result: ExecResult) -> None:
        super().__init__("127.0.0.1", 22, Path("/nonexistent/key"), Path("/nonexistent/kh"))
        self.result = result
        self.argvs: list[list[str]] = []

    async def run(self, argv: Sequence[str], *, timeout_s: float = 30.0) -> ExecResult:
        self.argvs.append(list(argv))
        return self.result


async def test_ls_glob_raises_on_nonzero_rc_instead_of_returning_empty() -> None:
    ssh = _ScriptedSSH(ExecResult(returncode=127, stdout="", stderr="env: python3: not found"))
    with pytest.raises(RemoteCommandError, match="rc=127"):
        await ssh.ls_glob("/workspace/mw/output/x*.png")


async def test_ls_glob_returns_sorted_paths_and_uses_explicit_venv_python() -> None:
    ssh = _ScriptedSSH(ExecResult(returncode=0, stdout="/a/1.png\n/a/2.png\n", stderr=""))
    assert await ssh.ls_glob("/a/*.png") == ["/a/1.png", "/a/2.png"]
    assert ssh.argvs[0][0] == REMOTE_PYTHON == "/opt/venv/bin/python3"


async def test_ls_glob_empty_match_with_rc0_is_a_genuine_empty_list() -> None:
    ssh = _ScriptedSSH(ExecResult(returncode=0, stdout="", stderr=""))
    assert await ssh.ls_glob("/nothing/*.png") == []


async def test_keepalive_invokes_the_explicit_venv_python(tmp_path: Path) -> None:
    ssh = _ScriptedSSH(ExecResult(returncode=0, stdout="", stderr=""))
    mgr = PodManager.__new__(PodManager)  # keepalive touches no manager state but the clock
    session = PodSession(
        session_id="00000000-0000-0000-0000-000000000001",
        pod_name="mw-comfy-00000001",
        pod_id="p1",
        cap_usd=3.0,
        deadline_epoch=2_000_000_000,
    )
    await PodManager.keepalive(mgr, session, ssh, seconds=60)
    assert ssh.argvs[0][0] == REMOTE_PYTHON
