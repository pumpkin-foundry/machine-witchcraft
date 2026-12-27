"""Tests for PodManager, D17 budget, RunPodAPI, health L1-L3, and recovery ladder (Inc 2-3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent.comfy import ComfyUIExecutionDetails, ComfyUIExecutionError, ComfyUISubmitError
from agent.pod import (
    ExecResult,
    GpuChoice,
    PodConfig,
    PodDownFailedError,
    PodManager,
    PodSession,
    PodState,
    PriceCeilingExceededError,
    RemotePod,
    RunRecoveryBudget,
    check_l3_required_nodes,
    compute_deadline_epoch,
    execute_recovery_ladder,
    is_managed_pod_name,
    recover_transport_blip,
    verify_and_kill_comfy_pid,
)


class FakeRunPodAPI:
    def __init__(self, pods: list[RemotePod] | None = None) -> None:
        self.pods: dict[str, RemotePod] = {p.pod_id: p for p in (pods or [])}
        self.terminated: list[str] = []
        self.fail_terminate: bool = False
        self.next_cost_per_hr: float = 0.69
        self.next_gpu: str = "NVIDIA A40"
        self.created_n = 0

    async def list_pods(self) -> list[RemotePod]:
        return list(self.pods.values())

    async def get_pod(self, pod_id: str) -> RemotePod | None:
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
        assert ports == ["22/tcp"]
        self.created_n += 1
        assert "MW_DEADLINE_EPOCH" in env
        pod = RemotePod(
            pod_id=f"pod_{self.created_n}",
            name=name,
            desired_status="RUNNING",
            image_ref=image_name,
            network_volume_id=network_volume_id,
            gpu_type_id=gpu_type_ids[0],
            datacenter_id=datacenter_ids[0],
            cost_per_hr=self.next_cost_per_hr,
            public_ip="1.2.3.4",
            ssh_port=22022,
            created_at=datetime.now(UTC),
        )
        self.pods[pod.pod_id] = pod
        return pod

    async def terminate_pod(self, pod_id: str) -> None:
        if self.fail_terminate:
            raise RuntimeError("503 RunPod API down")
        self.terminated.append(pod_id)
        self.pods.pop(pod_id, None)


class FakeSSH:
    def __init__(
        self, files: dict[str, bytes] | None = None, globs: list[str] | None = None
    ) -> None:
        self.files = dict(files or {})
        self.globs = list(globs or [])
        self.commands: list[list[str]] = []

    async def run(self, argv: Sequence[str], *, timeout_s: float = 30.0) -> ExecResult:
        self.commands.append(list(argv))
        return ExecResult(returncode=0, stdout="ok", stderr="")

    async def read_file(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    async def ls_glob(self, pattern: str) -> list[str]:
        return list(self.globs)


class FakeTunnel:
    def __init__(self) -> None:
        self.local_port = 8189
        self.ensure_calls = 0

    async def ensure(self) -> None:
        self.ensure_calls += 1

    async def close(self) -> None:
        pass


def _pod_config() -> PodConfig:
    return PodConfig(
        image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234",
        network_volume_id="m4st8dtubr",
        gpu_preferences=[
            GpuChoice(gpu_type_id="NVIDIA A40", min_vram_gb=48, max_price_per_hr=0.69),
            GpuChoice(gpu_type_id="NVIDIA L40S", min_vram_gb=48, max_price_per_hr=0.99),
        ],
        protected_pod_ids=frozenset({"train_pod_1"}),
        protected_volume_ids=frozenset({"hk9c7i87ke"}),
        session_cap_usd=3.0,
        image_status="accepted",
        registry_auth_id="reg_123",
    )


# --- Models & D17 worst-case deadline --------------------------------------


def test_pod_config_rejects_latest_tag_and_d17_uses_worst_case_price() -> None:
    with pytest.raises(ValidationError, match="latest"):
        PodConfig(
            image_ref="ghcr.io/rachitgoel89/mw-comfy:latest",
            network_volume_id="m4st8dtubr",
            gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)],
            image_status="accepted",
            registry_auth_id="reg_123",
        )

    assert is_managed_pod_name("mw-comfy-0123abcd")
    assert not is_managed_pod_name("mw-train-0123abcd")
    assert not is_managed_pod_name("mw-comfy-short")

    # Worst-case price is 0.99/hr -> floor(3.0 / 0.99 * 3600) = 10909s (D17).
    cfg = _pod_config()
    dl = compute_deadline_epoch(
        now_epoch=1_700_000_000, cap_usd=3.0, gpu_choices=cfg.gpu_preferences
    )
    assert dl == 1_700_000_000 + 10909


# --- PodManager up, adoption, price ceiling, down, pending_down, reap ------


async def test_up_creates_pod_and_down_terminates_and_cleans_known_hosts(tmp_path: Path) -> None:
    api = FakeRunPodAPI()
    mgr = PodManager(
        _pod_config(), api, state_dir=tmp_path, poll_interval_s=0.0, terminate_backoff_s=0.0
    )

    session = await mgr.up()
    assert session.state == PodState.READY
    assert session.pod_id == "pod_1"
    assert mgr.sessions_jsonl_path.exists()

    # Wall-clock budget remaining (F16)
    rem = mgr.budget_remaining_usd(
        session, now=(session.created_at_api or datetime.now(UTC)) + timedelta(hours=1)
    )
    assert rem == pytest.approx(3.0 - 0.69, abs=1e-4)

    # Create a dummy per-session known_hosts file and verify down() cleans it up.
    kh = mgr.known_hosts_for(session.session_id)
    kh.parent.mkdir(parents=True, exist_ok=True)
    kh.write_text("host key", encoding="utf-8")

    await mgr.down(session, reason="operator_down")
    assert session.state == PodState.TERMINATED
    assert "pod_1" in api.terminated
    assert not kh.exists()


async def test_up_terminates_immediately_on_price_ceiling_violation(tmp_path: Path) -> None:
    api = FakeRunPodAPI()
    api.next_cost_per_hr = 1.50  # exceeds A40 ceiling of 0.69 (PM-12)
    mgr = PodManager(
        _pod_config(), api, state_dir=tmp_path, poll_interval_s=0.0, terminate_backoff_s=0.0
    )

    with pytest.raises(PriceCeilingExceededError):
        await mgr.up()
    # Both choices (A40 ceiling 0.69, L40S ceiling 0.99) were tried and both terminated.
    assert api.terminated == ["pod_1", "pod_2"]
    assert api.pods == {}


async def test_down_failure_writes_pending_down_marker_and_warns(tmp_path: Path) -> None:
    api = FakeRunPodAPI()
    mgr = PodManager(
        _pod_config(), api, state_dir=tmp_path, poll_interval_s=0.0, terminate_backoff_s=0.0
    )
    session = await mgr.up()

    api.fail_terminate = True
    with pytest.raises(PodDownFailedError, match="pipeline.py pod reap --yes"):
        await mgr.down(session, reason="operator_down")

    assert mgr.pending_down_path.exists()
    warn = mgr.check_pending_down_warning()
    assert warn is not None
    assert "pending_down" in warn


async def test_reap_protects_training_pods_and_volumes(tmp_path: Path) -> None:
    pods = [
        RemotePod(
            pod_id="train_pod_1",
            name="mw-comfy-aaaa1111",
            desired_status="EXITED",
            network_volume_id="m4st8dtubr",
        ),
        RemotePod(
            pod_id="train_vol_pod",
            name="mw-comfy-bbbb2222",
            desired_status="EXITED",
            network_volume_id="hk9c7i87ke",  # protected volume!
        ),
        RemotePod(
            pod_id="orphan_managed",
            name="mw-comfy-cccc3333",
            desired_status="RUNNING",
            network_volume_id="m4st8dtubr",
        ),
        RemotePod(
            pod_id="unmanaged_other",
            name="my-manual-pod",
            desired_status="RUNNING",
            network_volume_id="m4st8dtubr",
        ),
    ]
    api = FakeRunPodAPI(pods)
    mgr = PodManager(
        _pod_config(), api, state_dir=tmp_path, poll_interval_s=0.0, terminate_backoff_s=0.0
    )

    dry = await mgr.reap(dry_run=True)
    assert dry == ["orphan_managed"]
    assert api.terminated == []

    real = await mgr.reap(dry_run=False)
    assert real == ["orphan_managed"]
    assert api.terminated == ["orphan_managed"]
    assert "train_pod_1" in api.pods
    assert "train_vol_pod" in api.pods
    assert "unmanaged_other" in api.pods


async def test_keepalive_bounded_by_deadline_and_find_outputs(tmp_path: Path) -> None:
    api = FakeRunPodAPI()
    mgr = PodManager(
        _pod_config(), api, state_dir=tmp_path, poll_interval_s=0.0, terminate_backoff_s=0.0
    )
    session = PodSession(
        session_id="00000000-0000-0000-0000-000000000001",
        pod_name="mw-comfy-00000001",
        pod_id="p1",
        cap_usd=3.0,
        deadline_epoch=1_700_000_500,
    )
    ssh = FakeSSH(globs=["/workspace/mw/output/mw/abc12345_0_1_00001_.png"])

    written = await mgr.keepalive(session, ssh, seconds=999_999)
    assert written == 1_700_000_500  # strictly capped by deadline_epoch

    refs = await mgr.find_outputs(ssh, "mw/abc12345_0_1")
    assert len(refs) == 1
    assert refs[0].filename == "abc12345_0_1_00001_.png"
    assert refs[0].subfolder == "mw"


# --- Inc 3: Health L3 + Recovery Ladder + RL-02 PID verification -----------


def test_health_l3_detects_missing_nodes() -> None:
    missing = check_l3_required_nodes(
        {"UNETLoader": {}, "VAELoader": {}},
        {"UNETLoader", "VAELoader", "ApplyPulidFlux"},
    )
    assert missing == ["ApplyPulidFlux"]


async def test_recovery_ladder_transport_submit_pid_verify_and_breaker() -> None:
    # TN-05: transport blip ONLY calls tunnel.ensure()
    tunnel = FakeTunnel()
    assert await recover_transport_blip(tunnel) == "tunnel_restored"
    assert tunnel.ensure_calls == 1

    # RL-02: never kills PID whose /proc/<pid>/cmdline lacks main.py
    bad_ssh = FakeSSH(
        files={"/run/mw/comfy.pid": b"4242\n", "/proc/4242/cmdline": b"/usr/sbin/sshd\x00"}
    )
    assert await verify_and_kill_comfy_pid(bad_ssh) is False
    assert bad_ssh.commands == []

    good_ssh = FakeSSH(
        files={
            "/run/mw/comfy.pid": b"4242\n",
            "/proc/4242/cmdline": b"python3\x00main.py\x00--listen\x00",
        }
    )
    assert await verify_and_kill_comfy_pid(good_ssh) is True
    assert good_ssh.commands == [["kill", "-TERM", "4242"]]

    budget = RunRecoveryBudget(max_recoveries=3, max_pod_replacements=1)

    async def _false() -> bool:
        return False

    async def _true() -> bool:
        return True

    # RL-10: ComfyUISubmitError -> no recovery
    act_submit = await execute_recovery_ladder(
        exc=ComfyUISubmitError(node_errors=(), status_code=400),
        budget=budget,
        ssh=good_ssh,
        free_memory_fn=_true,
        health_check_fn=_true,
        replace_pod_fn=_true,
    )
    assert act_submit == "none_submit_error"
    assert budget.recoveries_used == 0

    # /run/mw/comfy.failed -> straight to Step 3 (replace pod once)
    failed_ssh = FakeSSH(files={"/run/mw/comfy.failed": b"5 crashes"})
    oom_err = ComfyUIExecutionError(
        ComfyUIExecutionDetails(
            node_id="13",
            node_type="Sampler",
            exception_type="RuntimeError",
            exception_message="OOM",
        )
    )
    act_rep = await execute_recovery_ladder(
        exc=oom_err,
        budget=budget,
        ssh=failed_ssh,
        free_memory_fn=_true,
        health_check_fn=_true,
        replace_pod_fn=_true,
    )
    assert act_rep == "step3_replace_pod"
    assert budget.pod_replacements_used == 1

    # Second pod replacement in the same run trips the breaker (PM-24).
    act_trip = await execute_recovery_ladder(
        exc=oom_err,
        budget=budget,
        ssh=failed_ssh,
        free_memory_fn=_false,
        health_check_fn=_false,
        replace_pod_fn=_true,
    )
    assert act_trip == "breaker_tripped"


def test_parse_remote_pod_gpu_pod_shape_uses_type_id_not_display_name() -> None:
    from agent.pod import parse_remote_pod
    from tests.pod_fakes import gpu_pod_json

    pod = parse_remote_pod(gpu_pod_json("gpupod000001", cost=0.79, gpu_type_id="NVIDIA RTX A6000"))
    assert pod.pod_id == "gpupod000001"
    assert pod.cost_per_hr == 0.79
    assert pod.public_ip == "38.80.152.147"
    assert pod.ssh_port == 47257
    assert pod.gpu_type_id == "NVIDIA RTX A6000"  # the TYPE id
    assert pod.gpu_display_name == "RTX A6000"  # display name kept separately, never matched
    assert pod.datacenter_id == "CA-MTL-1"
    assert pod.created_at is not None


def test_parse_remote_pod_without_type_id_leaves_gpu_unknown() -> None:
    from agent.pod import parse_remote_pod
    from tests.pod_fakes import gpu_pod_json

    raw = gpu_pod_json()
    raw.pop("gpuTypeId")
    pod = parse_remote_pod(raw)
    assert pod.gpu_type_id is None  # never falls back to the display name
    assert pod.gpu_display_name == "A40"
    raw2 = gpu_pod_json(created_at=None)
    assert parse_remote_pod(raw2).created_at is None  # lastStartedAt is NOT a billing anchor
