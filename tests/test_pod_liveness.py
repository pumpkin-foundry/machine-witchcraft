"""H5: a pod held live by another process is never reaped or adopted; crashed sessions are."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from agent.pod import GpuChoice, PodConfig, PodManager, PodSession, PodState, RemotePod
from tests.pod_fakes import FakeClock, FaultyAPI

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE = "ghcr.io/rachitgoel89/mw-comfy:abc1234"
PROTECTED = "train_pod_1"

HOLDER = textwrap.dedent(
    """
    import asyncio, sys
    from pathlib import Path
    from agent.pod import GpuChoice, PodConfig, PodManager

    cfg = PodConfig(image_ref="ghcr.io/rachitgoel89/mw-comfy:abc1234", network_volume_id="m4st8dtubr",
        gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)], image_status="accepted", registry_auth_id="r")
    mgr = PodManager(cfg, None, state_dir=Path(sys.argv[1]), heartbeat_interval_s=0.2)

    async def main():
        await mgr.hold(sys.argv[2])
        print("HELD", flush=True)
        await asyncio.sleep(120)

    asyncio.run(main())
    """
)


def _cfg() -> PodConfig:
    return PodConfig(
        image_ref=IMAGE,
        network_volume_id="m4st8dtubr",
        gpu_preferences=[GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69)],
        protected_pod_ids=frozenset({PROTECTED}),
        image_status="accepted",
        registry_auth_id="reg_123",
    )


def _mgr(api: FaultyAPI, state: Path) -> PodManager:
    fc = FakeClock()
    return PodManager(
        _cfg(),
        api,
        state_dir=state,
        poll_interval_s=1.0,
        terminate_backoff_s=0.0,
        clock=fc.time,
        sleep=fc.sleep,
    )


def _pod(pod_id: str, name: str, **kw: object) -> RemotePod:
    from datetime import UTC, datetime

    base: dict[str, object] = {
        "pod_id": pod_id,
        "name": name,
        "desired_status": "RUNNING",
        "image_ref": IMAGE,
        "network_volume_id": "m4st8dtubr",
        "gpu_type_id": "NVIDIA A40",
        "cost_per_hr": 0.44,
        "public_ip": "1.2.3.4",
        "ssh_port": 22,
        "created_at": datetime.now(UTC),
    }
    base.update(kw)
    return RemotePod(**base)  # type: ignore[arg-type]


@contextmanager
def other_process_holding(state: Path, session_id: str) -> Iterator[subprocess.Popen[str]]:
    proc = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(state), session_id],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "HELD", proc.stderr.read() if proc.stderr else ""
        yield proc
    finally:
        proc.kill()
        proc.wait(timeout=10)


def _record(mgr: PodManager, session_id: str, pod_id: str, name: str) -> None:
    mgr._append_session_event(
        PodSession(
            session_id=session_id,
            pod_name=name,
            pod_id=pod_id,
            state=PodState.READY,
            cap_usd=3.0,
            deadline_epoch=1,
        ),
        "ready",
    )


async def test_pod_held_live_by_another_process_is_never_reaped_or_adopted(tmp_path: Path) -> None:
    sid = str(uuid.uuid4())
    api = FaultyAPI()
    # NOTE: session id is unrelated to the pod NAME: lookup must go pod_id -> session_id.
    api.pods["held1"] = _pod("held1", "mw-comfy-aaaa1111")
    mgr = _mgr(api, tmp_path)
    _record(mgr, sid, "held1", "mw-comfy-aaaa1111")

    with other_process_holding(tmp_path, sid):
        assert await mgr.reap(dry_run=True) == []
        assert await mgr.reap(dry_run=False) == []
        assert "held1" in api.pods

        session = await mgr.up()  # must neither adopt nor terminate the held pod
        assert session.pod_id != "held1"
        assert "held1" in api.pods

        # --all-managed is the explicit override that ignores liveness
        assert "held1" in await mgr.reap(dry_run=True, all_managed=True)


async def test_crashed_session_is_reaped(tmp_path: Path) -> None:
    sid = str(uuid.uuid4())
    api = FaultyAPI()
    api.pods["held1"] = _pod("held1", "mw-comfy-aaaa1111")
    mgr = _mgr(api, tmp_path)
    _record(mgr, sid, "held1", "mw-comfy-aaaa1111")

    with other_process_holding(tmp_path, sid) as proc:
        assert await mgr.reap(dry_run=True) == []
        proc.kill()  # crash: kernel drops the flock; heartbeat file is still fresh
        proc.wait(timeout=10)
        assert (tmp_path / "sessions" / f"{sid}.heartbeat").exists()
        assert await mgr.reap(dry_run=False) == ["held1"]
    assert "held1" not in api.pods


async def test_stale_heartbeat_with_lock_still_held_is_reaped(tmp_path: Path) -> None:
    sid = str(uuid.uuid4())
    api = FaultyAPI()
    api.pods["held1"] = _pod("held1", "mw-comfy-aaaa1111")
    mgr = _mgr(api, tmp_path)
    _record(mgr, sid, "held1", "mw-comfy-aaaa1111")

    with other_process_holding(tmp_path, sid) as proc:
        proc.kill()  # stop its heartbeat thread but keep the lock file contents
        proc.wait(timeout=10)
    # Simulate a wedged owner: lock held by a live fd in THIS process, heartbeat 10 min old.
    await mgr.hold(sid)
    old = time.time() - 600
    os.utime(tmp_path / "sessions" / f"{sid}.heartbeat", (old, old))
    other = _mgr(api, tmp_path)
    assert other._is_session_live(sid) is False
    assert await other.reap(dry_run=False) == ["held1"]
    mgr.release(sid)


async def test_own_hold_is_visible_as_live_and_release_clears_it(tmp_path: Path) -> None:
    sid = str(uuid.uuid4())
    mgr = _mgr(FaultyAPI(), tmp_path)
    await mgr.hold(sid)
    assert _mgr(FaultyAPI(), tmp_path)._is_session_live(sid) is True
    mgr.release(sid)
    assert _mgr(FaultyAPI(), tmp_path)._is_session_live(sid) is False
    assert not list((tmp_path / "sessions").glob(f"{sid}.*"))


async def test_up_holds_session_while_creating_and_releases_after(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    seen: list[bool] = []

    real_create = api.create_pod

    async def spy(**kw: object) -> RemotePod:
        sids = [p.stem for p in (tmp_path / "sessions").glob("*.lock")]
        seen.append(bool(sids) and _mgr(api, tmp_path)._is_session_live(sids[0]))
        return await real_create(**kw)  # type: ignore[arg-type]

    api.create_pod = spy  # type: ignore[method-assign]
    session = await mgr.up()
    assert seen == [True]
    assert not _mgr(api, tmp_path)._is_session_live(session.session_id)
    held = await mgr.up(hold=True)  # adopts the pod and keeps ownership
    assert _mgr(api, tmp_path)._is_session_live(held.session_id)
    mgr.release(held.session_id)


async def test_truncated_last_jsonl_line_is_tolerated_and_repaired(tmp_path: Path) -> None:
    api = FaultyAPI()
    mgr = _mgr(api, tmp_path)
    sid = str(uuid.uuid4())
    _record(mgr, sid, "p1", "mw-comfy-aaaa1111")
    with mgr.sessions_jsonl_path.open("a", encoding="utf-8") as f:
        f.write('\n  \n{"session_id": "' + str(uuid.uuid4()) + '", "pod_id": "p2", "pod_na')
    assert [r["session_id"] for r in mgr._read_session_records()] == [sid]
    api.pods["p1"] = _pod("p1", "mw-comfy-aaaa1111")
    assert await mgr.reap(dry_run=True) == ["p1"]  # reap does not crash

    sid2 = str(uuid.uuid4())
    _record(mgr, sid2, "p3", "mw-comfy-bbbb2222")  # append after the corrupt fragment
    assert [r["session_id"] for r in mgr._read_session_records()] == [sid, sid2]


async def test_reap_works_with_no_usable_local_state(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    api = FaultyAPI()
    api.pods["orphan"] = _pod("orphan", "mw-comfy-cccc3333")
    api.pods[PROTECTED] = _pod(PROTECTED, "mw-comfy-dddd4444")
    api.pods["trainvol"] = _pod("trainvol", "mw-comfy-eeee5555", network_volume_id="hk9c7i87ke")
    mgr = _mgr(api, blocker / "state")  # mkdir under a FILE fails: no local state possible
    assert await mgr.reap(dry_run=False) == ["orphan"]
    assert set(api.pods) == {PROTECTED, "trainvol"}


@pytest.mark.parametrize("protected", [PROTECTED, "trainvol"])
async def test_protected_pods_survive_all_managed_reap(tmp_path: Path, protected: str) -> None:
    api = FaultyAPI()
    api.pods[PROTECTED] = _pod(PROTECTED, "mw-comfy-dddd4444")
    api.pods["trainvol"] = _pod("trainvol", "mw-comfy-eeee5555", network_volume_id="hk9c7i87ke")
    mgr = _mgr(api, tmp_path)
    assert await mgr.reap(dry_run=False, all_managed=True, include_unmanaged=[protected]) == []
    assert protected in api.pods


async def test_hold_survives_a_gpu_fallback_and_protects_the_pod_from_reap(
    tmp_path: Path,
) -> None:
    api = FaultyAPI()
    api.cost_by_gpu = {"NVIDIA A40": 5.0}  # first choice is over its ceiling -> terminated
    two = _cfg().model_copy(
        update={
            "gpu_preferences": [
                GpuChoice(gpu_type_id="NVIDIA A40", max_price_per_hr=0.69),
                GpuChoice(gpu_type_id="NVIDIA L40S", max_price_per_hr=0.99),
            ]
        }
    )
    mgr = _mgr(api, tmp_path)
    mgr.config = two
    session = await mgr.up(hold=True)
    assert session.gpu_type_id == "NVIDIA L40S"  # a fallback really happened
    assert session.pod_id is not None
    assert session.session_id in mgr._held  # still held after the fallback released it once
    other = _mgr(api, tmp_path)  # "another process" view (new fd -> real flock conflict)
    assert other._is_session_live(session.session_id) is True
    assert await other.reap(dry_run=False) == []
    assert session.pod_id in api.pods
    mgr.release(session.session_id)


async def test_down_pod_terminates_one_managed_pod_and_refuses_the_rest(tmp_path: Path) -> None:
    from agent.pod import PodRefusedError

    api = FaultyAPI()
    api.pods["mine"] = _pod("mine", "mw-comfy-aaaa1111")
    api.pods[PROTECTED] = _pod(PROTECTED, "mw-comfy-bbbb2222")
    api.pods["trainvol"] = _pod("trainvol", "mw-comfy-cccc3333", network_volume_id="hk9c7i87ke")
    api.pods["other"] = _pod("other", "my-manual-pod")
    mgr = _mgr(api, tmp_path)
    for refused in (PROTECTED, "trainvol", "other", "nope"):
        with pytest.raises(PodRefusedError):
            await mgr.down_pod(refused, force=True)  # --force never overrides protection
    assert set(api.pods) == {"mine", PROTECTED, "trainvol", "other"}
    await mgr.down_pod("mine")
    assert set(api.pods) == {PROTECTED, "trainvol", "other"}


async def test_down_pod_refuses_a_live_session_unless_forced(tmp_path: Path) -> None:
    from agent.pod import PodRefusedError

    sid = str(uuid.uuid4())
    api = FaultyAPI()
    api.pods["held1"] = _pod("held1", "mw-comfy-aaaa1111")
    mgr = _mgr(api, tmp_path)
    _record(mgr, sid, "held1", "mw-comfy-aaaa1111")
    with other_process_holding(tmp_path, sid):
        with pytest.raises(PodRefusedError, match="live"):
            await mgr.down_pod("held1")
        assert "held1" in api.pods
        await mgr.down_pod("held1", force=True)
    assert "held1" not in api.pods
