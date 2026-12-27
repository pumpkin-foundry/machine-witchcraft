"""Behavioural tests for docker/mw-watchdog (the in-pod billing backstop).

The script has no ``.py`` suffix, so it is loaded as a module via importlib. HTTP is faked at the
``urllib.request.urlopen`` boundary (real Request objects, real JSON bodies, real HTTPError) and
time is a fake clock, so the tests exercise the same code path as the pod.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import json
import os
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

SCRIPT = (
    Path(os.environ.get("MW_WATCHDOG_UNDER_TEST", ""))
    if os.environ.get("MW_WATCHDOG_UNDER_TEST")
    else Path(__file__).resolve().parent.parent / "docker" / "mw-watchdog"
)

SENTINEL_KEY = "SENTINEL-not-a-real-key-0123456789"


def load_watchdog() -> types.ModuleType:
    loader = importlib.machinery.SourceFileLoader("mw_watchdog_under_test", str(SCRIPT))
    spec = importlib.util.spec_from_loader("mw_watchdog_under_test", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class StopLoop(Exception):
    """Raised by the fake sleep to prove a loop did not return on its own."""


class FakeClock:
    def __init__(self, start: float = 1_000_000.0, max_sleeps: int = 200) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self.max_sleeps = max_sleeps

    def time(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        if len(self.sleeps) > self.max_sleeps:
            raise StopLoop
        self.now += s


class _Resp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: object) -> None:
        return None


class FakeNet:
    """Fake urlopen. Scripts RunPod GraphQL + ComfyUI endpoints."""

    def __init__(self) -> None:
        self.terminate_mode = "errors200"  # errors200 | ok | http401 | http403 | missing
        self.terminate_ok_after = 0  # number of failing terminate calls before ok
        self.pod_after_terminate = "gone"  # gone | RUNNING | EXITED
        self.terminate_calls = 0
        self.terminated = False
        self.comfy_up = True
        self.queue: dict[str, Any] = {"queue_running": [], "queue_pending": []}
        self.history: dict[str, Any] = {}
        self.cost: float | None = None
        self.requests: list[Any] = []
        self.comfy_exc: BaseException | None = None
        self.confirm_mode = "normal"  # normal | errors_not_found

    def __call__(self, req: Any, timeout: float = 0) -> _Resp:
        self.requests.append(req)
        url = req if isinstance(req, str) else req.full_url
        if url.startswith("http://127.0.0.1:8188"):
            if self.comfy_exc is not None:
                raise self.comfy_exc
            if not self.comfy_up:
                raise urllib.error.URLError("refused")
            path = url.rsplit("8188", 1)[1]
            if path == "/system_stats":
                return _Resp({"system": {}})
            if path == "/queue":
                return _Resp(self.queue)
            if path == "/history":
                return _Resp(self.history)
            raise urllib.error.URLError("nope")
        assert "api_key" not in url, "API key must never be in the URL"
        query = json.loads(req.data.decode("utf-8"))["query"]
        if "podTerminate" in query:
            self.terminate_calls += 1
            mode = self.terminate_mode
            if mode in ("http401", "http403"):
                raise urllib.error.HTTPError(
                    url,
                    int(mode[-3:]),
                    "Forbidden",
                    {},
                    io.BytesIO(b"{}"),  # type: ignore[arg-type]
                )
            if mode == "errors200":
                return _Resp({"errors": [{"message": "Something went wrong"}], "data": None})
            if mode == "missing":
                return _Resp({"data": {}})
            if self.terminate_calls <= self.terminate_ok_after:
                return _Resp({"errors": [{"message": "boom"}]})
            self.terminated = True
            return _Resp({"data": {"podTerminate": None}})
        if "costPerHr" in query:
            if self.cost is None:
                return _Resp({"data": {"pod": None}})
            return _Resp(
                {
                    "data": {
                        "pod": {
                            "costPerHr": self.cost,
                            "createdAt": "1970-01-12T13:46:40Z",
                            "lastStartedAt": "1970-01-12T13:46:40Z",
                        }
                    }
                }
            )
        # confirm query
        if self.confirm_mode == "errors_not_found":
            return _Resp({"errors": [{"message": "Pod not found"}], "data": None})
        if not self.terminated:
            return _Resp({"data": {"pod": {"id": "p1", "desiredStatus": "RUNNING"}}})
        if self.pod_after_terminate == "gone":
            return _Resp({"data": {"pod": None}})
        return _Resp({"data": {"pod": {"id": "p1", "desiredStatus": self.pod_after_terminate}}})


@pytest.fixture
def env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[types.ModuleType, FakeNet, FakeClock]:
    wd = load_watchdog()
    net = FakeNet()
    clock = FakeClock()
    monkeypatch.setattr(urllib.request, "urlopen", net)
    monkeypatch.setattr(wd.time, "time", clock.time)
    monkeypatch.setattr(wd.time, "sleep", clock.sleep)
    monkeypatch.setattr(wd, "RUN_DIR", tmp_path, raising=False)
    monkeypatch.setenv("RUNPOD_POD_ID", "p1")
    monkeypatch.setenv("MW_POD_API_KEY", SENTINEL_KEY)
    monkeypatch.setenv("MW_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("MW_IDLE_TIMEOUT_S", "900")
    monkeypatch.setenv("MW_CAP_USD", "3.0")
    monkeypatch.delenv("MW_DEADLINE_EPOCH", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    return wd, net, clock


def test_main_never_returns_when_terminate_is_http200_with_errors(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "errors200"
    with pytest.raises(StopLoop):
        wd.main()
    assert net.terminate_calls > 3  # kept retrying, never declared success


def test_main_never_returns_when_terminate_response_lacks_podterminate(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "missing"
    with pytest.raises(StopLoop):
        wd.main()


def test_terminate_ok_but_pod_still_running_keeps_looping(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "ok"
    net.pod_after_terminate = "RUNNING"
    with pytest.raises(StopLoop):
        wd.main()


@pytest.mark.parametrize("after", ["gone", "EXITED"])
def test_main_returns_zero_only_after_confirmation(
    env: tuple[types.ModuleType, FakeNet, FakeClock],
    monkeypatch: pytest.MonkeyPatch,
    after: str,
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "ok"
    net.terminate_ok_after = 2
    net.pod_after_terminate = after
    assert wd.main() == 0
    assert net.terminated
    assert net.terminate_calls == 3


@pytest.mark.parametrize("mode", ["http401", "http403"])
def test_forbidden_key_escalates_loudly_and_keeps_looping(
    env: tuple[types.ModuleType, FakeNet, FakeClock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = mode
    with pytest.raises(StopLoop):
        wd.main()
    assert (tmp_path / "WATCHDOG_KEY_FORBIDDEN").exists()
    assert 60.0 in clock.sleeps


def test_deadline_reached_while_queue_running_terminates(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 100))
    net.terminate_mode = "ok"
    net.queue = {"queue_running": [["job"]], "queue_pending": []}
    assert wd.main() == 0
    assert net.terminated
    assert clock.now >= 1_000_000 + 100


def test_new_history_keys_reset_idle_timer_and_idle_expires_without_them(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 100_000))
    monkeypatch.setenv("MW_IDLE_TIMEOUT_S", "300")
    net.terminate_mode = "ok"
    start = clock.now
    real_sleep = clock.sleep
    n = {"i": 0}

    def sleeper(s: float) -> None:
        real_sleep(s)
        n["i"] += 1
        if n["i"] <= 40:  # a new finished job every poll for 40 polls (~20 min)
            net.history[f"prompt-{n['i']}"] = {}

    monkeypatch.setattr(wd.time, "sleep", sleeper)
    assert wd.main() == 0
    busy_for = clock.now - start
    assert busy_for > 40 * 30  # kept alive past the 300s idle limit by /history growth
    assert busy_for < 40 * 30 + 300 + 120  # then idles out


def test_hard_cap_beats_activity_even_with_fresh_history(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 600))
    net.terminate_mode = "ok"
    real_sleep = clock.sleep

    def sleeper(s: float) -> None:
        real_sleep(s)
        net.history[f"k{len(clock.sleeps)}"] = {}
        net.queue = {"queue_running": [["job"]], "queue_pending": []}

    monkeypatch.setattr(wd.time, "sleep", sleeper)
    assert wd.main() == 0
    assert clock.now < 1_000_000 + 600 + 120


def test_deadline_is_persisted_and_survives_restart_without_env(
    env: tuple[types.ModuleType, FakeNet, FakeClock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wd, net, clock = env
    first = wd.resolve_deadline(None, tmp_path / "deadline", clock.now)
    assert first == int(clock.now) + 3600
    clock.now += 3000  # supervisor restarts the watchdog near the cap
    again = wd.resolve_deadline(None, tmp_path / "deadline", clock.now)
    assert again == first  # not recomputed: no fresh cap
    # env can only tighten, never extend, a persisted deadline
    assert wd.resolve_deadline(str(first + 9999), tmp_path / "deadline", clock.now) == first
    assert wd.resolve_deadline(str(first - 100), tmp_path / "deadline", clock.now) == first - 100


def test_deadline_only_tightens_from_api_cost(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    net.cost = 3.0  # $3 cap / $3 per hr = 3600s from createdAt (epoch 1_000_000)
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(1_000_000 + 99_999))
    net.terminate_mode = "ok"
    assert wd.main() == 0
    assert clock.now < 1_000_000 + 3600 + 120


def test_full_volume_does_not_kill_the_watchdog(
    env: tuple[types.ModuleType, FakeNet, FakeClock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wd, net, clock = env

    def boom(*a: object, **k: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("builtins.print", boom)
    wd._log("hello")  # must not raise
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "ok"
    assert wd.main() == 0


def test_api_key_never_in_url_or_logs(
    env: tuple[types.ModuleType, FakeNet, FakeClock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "ok"
    wd.main()
    out = capsys.readouterr()
    assert SENTINEL_KEY not in out.out + out.err
    gql = [r for r in net.requests if not isinstance(r, str) and "graphql" in r.full_url]
    assert gql
    assert all(r.get_header("Authorization") == f"Bearer {SENTINEL_KEY}" for r in gql)


def test_error_body_with_not_found_text_is_not_proof_the_pod_is_gone(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "ok"
    net.confirm_mode = "errors_not_found"  # e.g. a malformed query / permission message
    with pytest.raises(StopLoop):
        wd.main()


def test_http_client_errors_do_not_crash_the_loop_and_idle_still_fires(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client

    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 100_000))
    monkeypatch.setenv("MW_IDLE_TIMEOUT_S", "300")
    net.terminate_mode = "ok"
    net.comfy_exc = http.client.IncompleteRead(b"partial")  # not an OSError subclass
    start = clock.now
    assert wd.main() == 0  # survived ~10 failing polls and terminated
    assert 300 <= clock.now - start < 300 + 60


def test_restart_does_not_reset_the_idle_timer(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 100_000))
    monkeypatch.setenv("MW_IDLE_TIMEOUT_S", "900")
    net.terminate_mode = "ok"
    start = clock.now
    real_sleep = clock.sleep
    count = {"n": 0}

    def crash_after_20_polls(s: float) -> None:
        real_sleep(s)
        count["n"] += 1
        if count["n"] == 20:  # ~600 s idle, then the supervisor "restarts" the process
            raise StopLoop

    monkeypatch.setattr(wd.time, "sleep", crash_after_20_polls)
    with pytest.raises(StopLoop):
        wd.main()
    monkeypatch.setattr(wd.time, "sleep", real_sleep)
    assert wd.main() == 0  # a fresh process
    assert clock.now - start < 900 + 60  # NOT 600 + 900: idle measured from the first start


def test_watchdog_touches_its_heartbeat_every_loop_and_tolerates_unwritable_dir(
    env: tuple[types.ModuleType, FakeNet, FakeClock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 100_000))
    seen: list[str] = []
    real_sleep = clock.sleep

    def sleeper(s: float) -> None:
        seen.append((tmp_path / "watchdog.heartbeat").read_text(encoding="utf-8"))
        real_sleep(s)
        if len(seen) == 3:
            raise StopLoop

    monkeypatch.setattr(wd.time, "sleep", sleeper)
    with pytest.raises(StopLoop):
        wd.main()
    assert [int(x) for x in seen] == [1_000_000, 1_000_030, 1_000_060]  # fresh every loop


def test_unwritable_heartbeat_does_not_kill_the_loop(
    env: tuple[types.ModuleType, FakeNet, FakeClock], monkeypatch: pytest.MonkeyPatch
) -> None:
    wd, net, clock = env
    monkeypatch.setenv("MW_DEADLINE_EPOCH", str(int(clock.now) + 10))
    net.terminate_mode = "ok"
    monkeypatch.setattr(
        wd.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "full"))
    )
    assert wd.main() == 0
