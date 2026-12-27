"""CRIT-1 guard: up() refuses a provisional (old-watchdog) image unless explicitly overridden."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

import pod_cli
from agent.pod import PodConfig, PodManager
from agent.pod.manager import ProvisionalImageError
from tests.pod_fakes import FakeClock, FaultyAPI

REPO = Path(__file__).resolve().parent.parent
DIGEST = "ghcr.io/rachitgoel89/mw-comfy@sha256:" + "a" * 64


def _cfg(status: str) -> PodConfig:
    return PodConfig.model_validate(
        {
            "image_ref": DIGEST,
            "image_status": status,
            "network_volume_id": "m4st8dtubr",
            "gpu_preferences": [{"gpu_type_id": "NVIDIA A40", "max_price_per_hr": 0.69}],
            "registry_auth_id": "r",
        }
    )


def _key_with_pub(tmp_path: Path) -> Path:
    key = tmp_path / "id"
    Path(str(key) + ".pub").write_text(
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl x\n",
        encoding="utf-8",
    )
    return key


def _mgr(cfg: PodConfig, api: FaultyAPI, tmp_path: Path) -> PodManager:
    fc = FakeClock()
    return PodManager(
        cfg, api, state_dir=tmp_path, poll_interval_s=1.0, clock=fc.time, sleep=fc.sleep
    )


def test_shipped_config_is_pinned_to_the_pod_v2_digest_and_provisional_unverified() -> None:
    raw = json.loads((REPO / "configs" / "pod.json").read_text(encoding="utf-8"))
    assert raw["image_status"] == "provisional_unverified"
    cfg = PodConfig.model_validate(raw)
    assert cfg.image_status == "provisional_unverified"
    assert cfg.image_ref.endswith(
        "@sha256:2daece9ada9e9a5f5ff075277dc6e99b1d0e8c73ba1fee77296e4e84289a115a"
    )
    note = cfg.provisional_note or ""
    assert "v0.30.0" in note
    assert "49385871299" in note
    assert "NOT verified" in note


def test_image_status_enum_accepts_exactly_the_three_states() -> None:
    for status in ("provisional_old_watchdog", "provisional_unverified", "accepted"):
        assert _cfg(status).image_status == status


async def test_up_refuses_provisional_unverified_before_any_api_call(tmp_path: Path) -> None:
    api = FaultyAPI()
    with pytest.raises(ProvisionalImageError, match="unverified"):
        await _mgr(_cfg("provisional_unverified"), api, tmp_path).up()
    assert api.calls == []


async def test_allow_provisional_unverified_warns_with_its_own_wording(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    api = FaultyAPI()
    with caplog.at_level(logging.WARNING):
        session = await _mgr(_cfg("provisional_unverified"), api, tmp_path).up(
            allow_provisional=True
        )
    assert session.pod_id in api.pods
    assert "unverified" in caplog.text
    assert "OLD" not in caplog.text


def test_image_status_is_a_validated_enum_and_defaults_to_the_safe_value() -> None:
    with pytest.raises(ValidationError):
        _cfg("probably_fine")
    raw = {
        "image_ref": DIGEST,
        "network_volume_id": "v",
        "gpu_preferences": [{"gpu_type_id": "x", "max_price_per_hr": 1.0}],
        "registry_auth_id": "r",
    }
    assert PodConfig.model_validate(raw).image_status == "provisional_old_watchdog"


async def test_up_refuses_provisional_image_before_any_api_call(tmp_path: Path) -> None:
    api = FaultyAPI()
    with pytest.raises(ProvisionalImageError, match="OLD"):
        await _mgr(_cfg("provisional_old_watchdog"), api, tmp_path).up()
    assert api.calls == []  # not even list_pods
    assert not (tmp_path / "pod_sessions.jsonl").exists()


async def test_allow_provisional_proceeds_with_a_loud_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    api = FaultyAPI()
    with caplog.at_level(logging.WARNING):
        session = await _mgr(_cfg("provisional_old_watchdog"), api, tmp_path).up(
            allow_provisional=True
        )
    assert session.pod_id in api.pods
    assert "OLD" in caplog.text
    assert "supervised" in caplog.text


async def test_accepted_image_needs_no_override(tmp_path: Path) -> None:
    api = FaultyAPI()
    session = await _mgr(_cfg("accepted"), api, tmp_path).up()
    assert session.pod_id in api.pods


async def test_cli_up_refuses_without_flag_and_warns_loudly_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FaultyAPI()
    monkeypatch.setattr(pod_cli, "HttpxRunPodAPI", lambda: api)
    key = _key_with_pub(tmp_path)
    cfg = _cfg("provisional_old_watchdog").model_copy(update={"ssh_key_path": key})
    parser = pod_cli.build_parser()

    args = parser.parse_args(["--state-dir", str(tmp_path), "up"])
    assert await pod_cli._run(args, cfg) == 4
    err = capsys.readouterr().err
    assert "provisional" in err
    assert "--allow-provisional-image" in err
    assert api.calls == []

    args = parser.parse_args(["--state-dir", str(tmp_path), "up", "--allow-provisional-image"])
    assert await pod_cli._run(args, cfg) == 0
    err = capsys.readouterr().err
    assert "OLD" in err
    assert "supervised" in err
    assert api.create_log
