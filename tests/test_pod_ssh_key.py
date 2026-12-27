"""Billing guard: a pod we cannot SSH into still bills, so up() needs a valid public key."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import pod_cli
from agent.pod import PodConfig, PodManager
from agent.pod.models import RemotePod
from agent.pod.sshkey import SshPubkeyError, load_ssh_pubkey
from tests.pod_fakes import FakeClock, FaultyAPI

ED = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl user@mac"
DIGEST = "ghcr.io/rachitgoel89/mw-comfy@sha256:" + "a" * 64


def _cfg(key: Path) -> PodConfig:
    return PodConfig.model_validate(
        {
            "image_ref": DIGEST,
            "image_status": "accepted",
            "network_volume_id": "m4st8dtubr",
            "gpu_preferences": [{"gpu_type_id": "NVIDIA A40", "max_price_per_hr": 0.69}],
            "registry_auth_id": "r",
            "ssh_key_path": str(key),
        }
    )


def _write_pub(key: Path, text: str) -> None:
    Path(str(key) + ".pub").write_text(text, encoding="utf-8")


def test_loader_accepts_a_single_public_key_line(tmp_path: Path) -> None:
    key = tmp_path / "id"
    _write_pub(key, ED + "\n")
    assert load_ssh_pubkey(key) == ED


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaA==\n-----END OPENSSH PRIVATE KEY-----\n",
        ED + "\n-----BEGIN OPENSSH PRIVATE KEY-----\nxx\n",
        "hello world",
        ED + "\n" + ED,
        "ssh-ed25519 not-base64!!!",
        "ssh-dss AAAAB3NzaC1kc3M= weak",
    ],
)
def test_loader_rejects_invalid_or_private_material(tmp_path: Path, text: str) -> None:
    key = tmp_path / "id"
    _write_pub(key, text)
    with pytest.raises(SshPubkeyError) as exc:
        load_ssh_pubkey(key)
    assert "b3BlbnNzaA" not in str(exc.value)  # key bytes are never echoed
    assert "AAAAC3NzaC1" not in str(exc.value)


def test_loader_missing_file_names_the_expected_path(tmp_path: Path) -> None:
    with pytest.raises(SshPubkeyError, match=r"id\.pub"):
        load_ssh_pubkey(tmp_path / "id")


@pytest.mark.parametrize("kind", ["missing", "private", "garbage"])
async def test_cli_up_refuses_before_any_api_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    api = FaultyAPI()
    monkeypatch.setattr(pod_cli, "HttpxRunPodAPI", lambda: api)
    key = tmp_path / "id"
    if kind == "private":
        _write_pub(key, "-----BEGIN OPENSSH PRIVATE KEY-----\nSECRETSECRET\n")
    elif kind == "garbage":
        _write_pub(key, "nope")
    args = pod_cli.build_parser().parse_args(["--state-dir", str(tmp_path / "st"), "up"])
    assert await pod_cli._run(args, _cfg(key)) == 5
    cap = capsys.readouterr()
    assert api.calls == []
    assert "SECRETSECRET" not in cap.err + cap.out
    assert "ssh" in cap.err.lower()


class _EnvCapturingAPI(FaultyAPI):
    def __init__(self) -> None:
        super().__init__()
        self.envs: list[Mapping[str, str]] = []

    async def create_pod(self, *, env: Mapping[str, str], **kw: Any) -> RemotePod:
        self.envs.append(dict(env))
        return await super().create_pod(env=env, **kw)


async def test_cli_up_with_a_valid_pub_sets_mw_ssh_pubkey_in_the_create_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _EnvCapturingAPI()
    monkeypatch.setattr(pod_cli, "HttpxRunPodAPI", lambda: api)
    key = tmp_path / "id"
    _write_pub(key, ED + "\n")
    args = pod_cli.build_parser().parse_args(["--state-dir", str(tmp_path / "st"), "up"])
    assert await pod_cli._run(args, _cfg(key)) == 0
    assert api.envs[0]["MW_SSH_PUBKEY"] == ED


async def test_manager_up_refuses_when_constructed_with_a_key_error(tmp_path: Path) -> None:
    api = FaultyAPI()
    fc = FakeClock()
    mgr = PodManager(
        _cfg(tmp_path / "id"),
        api,
        state_dir=tmp_path,
        ssh_pubkey_error="no key",
        clock=fc.time,
        sleep=fc.sleep,
    )
    with pytest.raises(SshPubkeyError, match="no key"):
        await mgr.up()
    assert api.calls == []


def test_key_is_never_logged_beyond_its_type(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    key = tmp_path / "id"
    _write_pub(key, ED)
    with caplog.at_level("DEBUG"):
        load_ssh_pubkey(key)
    assert "AAAAC3NzaC1" not in caplog.text
