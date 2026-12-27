"""PodManager lifecycle, flock serialization, budget tracking, and global kill switch (Inc 2)."""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from agent.pod.models import (
    GpuChoice,
    OutputRef,
    PodConfig,
    PodSession,
    PodState,
    RemotePod,
    compute_deadline_epoch,
    is_managed_pod_name,
    utc_now,
    validate_image_ref,
)
from agent.pod.runpod_api import NoCapacityError, RunPodAPI, RunPodAPIError, safe_error_summary
from agent.pod.sshexec import REMOTE_PYTHON, SSHExecProtocol
from agent.pod.sshkey import SshPubkeyError
from agent.qa.calibrate import default_state_dir

logger = logging.getLogger(__name__)


class PriceCeilingExceededError(RuntimeError):
    """Raised when a newly created pod's ``costPerHr`` exceeds the configured ceiling (PM-12)."""


class PodSpecMismatchError(RuntimeError):
    """The created pod's GPU type or price cannot be verified against the requested choice.

    Raised (after terminating the pod) instead of guessing a ceiling: fail closed.
    """


class ProvisionalImageError(RuntimeError):
    """up() refused: the configured image is provisional (known-buggy in-pod watchdog)."""


PROVISIONAL_WARNING = (
    "the configured image is PROVISIONAL: its in-pod backstop is the OLD buggy watchdog "
    "(exits after any HTTP 200 incl. GraphQL errors, unsupervised, started after the volume "
    "mkdir). Only a supervised session that watches `pod status` and can reap by hand is safe."
)

PROVISIONAL_UNVERIFIED_WARNING = (
    "the configured image is PROVISIONAL (unverified): the watchdog/entrypoint are fixed but "
    "the image is NOT yet proven on a GPU pod or by a render-parity run. Use a supervised "
    "session that watches `pod status` and can reap by hand."
)


def provisional_warning(image_status: str) -> str:
    """Per-state wording for the provisional-image warning."""
    if image_status == "provisional_unverified":
        return PROVISIONAL_UNVERIFIED_WARNING
    return PROVISIONAL_WARNING


class PodRefusedError(RuntimeError):
    """``down_pod`` refused: protected, unmanaged, unknown, or held live by another session."""


class PodVanishedError(RuntimeError):
    """The pod disappeared (or reached a terminal state) while booting: not retryable."""


class PodDownFailedError(RuntimeError):
    """Raised when ``down()`` fails to terminate a pod; writes ``pending_down`` marker (PM-09)."""


def _is_not_found(exc: BaseException) -> bool:
    """True when a terminate/get failure means the pod no longer exists (idempotent success)."""
    if getattr(exc, "status_code", None) == 404:
        return True
    return "not found" in str(exc).lower()


def _fsync_append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    # A crash mid-write leaves a last line without "\n"; appending directly would glue the new
    # record onto the corrupt fragment and lose BOTH. Start a fresh line first.
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as rf:
            rf.seek(-1, os.SEEK_END)
            if rf.read(1) != b"\n":
                line = "\n" + line
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _is_protected(pod: RemotePod, config: PodConfig) -> bool:
    if pod.pod_id in config.protected_pod_ids:
        return True
    if pod.network_volume_id and pod.network_volume_id in config.protected_volume_ids:
        return True
    return False


@dataclass
class _HeldSession:
    handle: IO[str]
    task: asyncio.Task[None]
    lock_path: Path
    hb_path: Path


class PodManager:
    """Manages disposable RunPod ComfyUI pods with strict budget and safety invariants."""

    def __init__(
        self,
        config: PodConfig,
        api: RunPodAPI,
        *,
        state_dir: Path | None = None,
        ssh_pubkey: str = "",
        ssh_pubkey_error: str | None = None,
        poll_interval_s: float = 2.0,
        terminate_attempts: int = 4,
        terminate_backoff_s: float = 2.0,
        down_poll_attempts: int = 30,
        ambiguous_relist_attempts: int = 6,
        ambiguous_relist_interval_s: float = 10.0,
        heartbeat_interval_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config
        self.api = api
        self.state_dir = state_dir if state_dir is not None else default_state_dir()
        self.ssh_pubkey = ssh_pubkey
        self.ssh_pubkey_error = ssh_pubkey_error
        self.poll_interval_s = poll_interval_s
        self.terminate_attempts = terminate_attempts
        self.terminate_backoff_s = terminate_backoff_s
        self.down_poll_attempts = down_poll_attempts
        self.ambiguous_relist_attempts = ambiguous_relist_attempts
        self.ambiguous_relist_interval_s = ambiguous_relist_interval_s
        self.heartbeat_interval_s = heartbeat_interval_s
        self._held: dict[str, _HeldSession] = {}
        self._clock = clock
        self._sleep = sleep
        self._seq = 0

    @property
    def sessions_jsonl_path(self) -> Path:
        return self.state_dir / "pod_sessions.jsonl"

    @property
    def pending_down_path(self) -> Path:
        return self.state_dir / "pending_down"

    def known_hosts_for(self, session_id: str) -> Path:
        return self.state_dir / "known_hosts" / session_id

    def check_pending_down_warning(self) -> str | None:
        """Return a warning message if a previous ``down()`` failed (PM-09)."""
        if self.pending_down_path.exists():
            content = self.pending_down_path.read_text(encoding="utf-8").strip()
            msg = (
                f"WARNING: pending_down marker present ({self.pending_down_path}): {content}. "
                "Verify no orphan pod is billing and run `pipeline.py pod reap --yes`."
            )
            logger.warning(msg)
            return msg
        return None

    def _append_session_event(self, session: PodSession, kind: str) -> None:
        self._seq += 1
        rec: dict[str, Any] = {
            "seq": self._seq,
            "session_id": session.session_id,
            "pod_name": session.pod_name,
            "pod_id": session.pod_id,
            "state": str(session.state),
            "gpu_type_id": session.gpu_type_id,
            "price_per_hr": session.price_per_hr,
            "cap_usd": session.cap_usd,
            "deadline_epoch": session.deadline_epoch,
            "created_at": (
                session.created_at_api.strftime("%Y-%m-%dT%H:%M:%SZ")
                if session.created_at_api
                else utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
            ),
            "ended_at": (
                session.ended_at.strftime("%Y-%m-%dT%H:%M:%SZ") if session.ended_at else None
            ),
            "end_reason": session.end_reason,
            "ended_at_source": session.ended_at_source or "unknown",
            "billed_usd": session.billed_usd,
            "kind": kind,
            "ts": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _fsync_append_jsonl(self.sessions_jsonl_path, rec)

    @contextmanager
    def _exclusive_pod_lock(self) -> Any:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_dir / "pod.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    # -- session liveness (owner lock + heartbeat), PM-27/28 ------------------------------

    @property
    def sessions_dir(self) -> Path:
        return self.state_dir / "sessions"

    def _is_session_live(self, session_id: str, *, max_heartbeat_age_s: float = 120.0) -> bool:
        """Live iff ANOTHER open file description holds the session flock AND the heartbeat is
        fresh (<= 120s). A jsonl line alone never makes a session live; a crashed owner's lock is
        released by the kernel, a wedged owner's heartbeat goes stale: both become reapable."""
        lock_path = self.sessions_dir / f"{session_id}.lock"
        hb_path = self.sessions_dir / f"{session_id}.heartbeat"
        try:
            age = time.time() - hb_path.stat().st_mtime
            if age > max_heartbeat_age_s or not lock_path.exists():
                return False
            with lock_path.open("a+", encoding="utf-8") as f:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True  # another live owner holds the lock
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                return False
        except OSError:
            return False

    def _read_session_records(self) -> list[dict[str, Any]]:
        """Parse pod_sessions.jsonl tolerating blank/truncated/garbage lines (PM-28)."""
        try:
            raw = self.sessions_jsonl_path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return []
        except OSError:
            logger.exception("cannot read %s; treating as empty", self.sessions_jsonl_path)
            return []
        records: list[dict[str, Any]] = []
        for n, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("skipping corrupt line %d of %s", n, self.sessions_jsonl_path)
                continue
            if isinstance(rec, dict) and isinstance(rec.get("session_id"), str):
                records.append(rec)
        return records

    def _session_ids_for_pod(self, pod: RemotePod) -> set[str]:
        """Session ids recorded against this pod id (or, before the id was known, its name)."""
        ids: set[str] = set()
        for rec in self._read_session_records():
            if rec.get("pod_id") == pod.pod_id or (
                rec.get("pod_id") is None and rec.get("pod_name") == pod.name
            ):
                ids.add(str(rec["session_id"]))
        return ids

    def _pod_is_live(self, pod: RemotePod) -> bool:
        """True when ANY session recorded for this pod is held live by some process."""
        return any(self._is_session_live(sid) for sid in self._session_ids_for_pod(pod))

    async def hold(self, session_id: str) -> None:
        """Become the live owner of ``session_id``: take its flock and start the heartbeat."""
        if session_id in self._held:
            return
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.sessions_dir / f"{session_id}.lock"
        hb_path = self.sessions_dir / f"{session_id}.heartbeat"
        handle = lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise
        hb_path.touch()
        task = asyncio.get_running_loop().create_task(self._heartbeat_loop(hb_path))
        self._held[session_id] = _HeldSession(handle, task, lock_path, hb_path)

    async def _heartbeat_loop(self, hb_path: Path) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_interval_s)
            try:
                os.utime(hb_path)
            except OSError:
                logger.exception("heartbeat write failed for %s", hb_path)

    def release(self, session_id: str) -> None:
        """Stop owning ``session_id`` (idempotent)."""
        held = self._held.pop(session_id, None)
        if held is None:
            return
        held.task.cancel()
        for path in (held.hb_path, held.lock_path):
            path.unlink(missing_ok=True)
        held.handle.close()  # releases the flock

    def _real_deadline_epoch(self, pod: RemotePod) -> int | None:
        """The pod's REAL deadline: createdAt + cap / max(actual price, worst-case price).

        Anchored on the API ``createdAt`` (never ``lastStartedAt``, which moves on restart).
        Returns None when the anchor or price is unknown (the caller must refuse adoption).
        """
        if pod.created_at is None or pod.cost_per_hr is None or pod.cost_per_hr <= 0:
            return None
        worst = max(c.max_price_per_hr for c in self.config.gpu_preferences)
        seconds = math.floor(self.config.session_cap_usd / max(pod.cost_per_hr, worst) * 3600.0)
        return int(pod.created_at.timestamp()) + seconds

    def _can_adopt(self, pod: RemotePod, *, min_remaining_s: int = 300) -> bool:
        if _is_protected(pod, self.config):
            return False
        if not is_managed_pod_name(pod.name):
            return False
        if pod.network_volume_id != self.config.network_volume_id:
            return False
        if pod.image_ref != self.config.image_ref:
            return False
        if pod.desired_status != "RUNNING":
            return False
        choice = self._choice_for_gpu(pod.gpu_type_id)
        if choice is None or pod.cost_per_hr is None or pod.cost_per_hr > choice.max_price_per_hr:
            return False  # unknown GPU / price over its ceiling: never adopt
        deadline = self._real_deadline_epoch(pod)
        if deadline is None:
            return False  # budget anchor unknown: refuse
        return (deadline - utc_now().timestamp()) >= min_remaining_s

    def _choice_for_gpu(self, gpu_type_id: str | None) -> GpuChoice | None:
        """Match on the exact GPU TYPE id; ``None`` when unknown (never a default ceiling)."""
        if gpu_type_id is None:
            return None
        for choice in self.config.gpu_preferences:
            if choice.gpu_type_id == gpu_type_id:
                return choice
        return None

    # -- pending_down marker (one line per un-confirmed pod / pod name) --------------------

    @contextmanager
    def _marker_lock(self) -> Any:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "pending_down.lock").open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _marker_lines(self) -> list[str]:
        try:
            raw = self.pending_down_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        return [ln for ln in raw.splitlines() if ln.strip()]

    def _marker_write(self, lines: list[str]) -> None:
        if not lines:
            self.pending_down_path.unlink(missing_ok=True)
            return
        tmp = self.pending_down_path.with_name("pending_down.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, self.pending_down_path)

    def _marker_add(self, key: str, session: PodSession, reason: str) -> None:
        """Record an un-confirmed termination BEFORE the terminate call (PM-09)."""
        try:
            with self._marker_lock():
                lines = [ln for ln in self._marker_lines() if not ln.startswith(f"{key} ")]
                lines.append(f"{key} session_id={session.session_id} reason={reason}")
                self._marker_write(lines)
        except OSError:
            logger.exception("could not write pending_down marker for %s", key)

    def _marker_remove(self, key: str) -> None:
        try:
            with self._marker_lock():
                self._marker_write(
                    [ln for ln in self._marker_lines() if not ln.startswith(f"{key} ")]
                )
        except OSError:
            logger.exception("could not update pending_down marker for %s", key)

    def _append_event_safe(self, session: PodSession, kind: str) -> None:
        """Journal write that can never stop a termination (disk full, bad perms, ...)."""
        try:
            self._append_session_event(session, kind)
        except OSError:
            logger.exception("could not append %s event for session %s", kind, session.session_id)

    # -- cancellation-safe execution ------------------------------------------------------

    @staticmethod
    async def _run_to_completion(coro: Coroutine[Any, Any, Any]) -> None:
        """Run ``coro`` to completion even if the awaiting task is cancelled (PM-10).

        Cancellation is re-raised only AFTER the work has finished. This does not rely on a
        single ``asyncio.shield``: a second cancel while waiting is absorbed too.
        """
        work = asyncio.ensure_future(coro)
        cancelled = False
        while True:
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                if work.cancelled():
                    raise
                cancelled = True
                continue
            break
        if cancelled:
            raise asyncio.CancelledError

    # -- termination primitives ---------------------------------------------------------------

    async def _is_gone(self, pod_id: str) -> bool | None:
        """True/False from a SUCCESSFUL pod query; None when the query itself failed."""
        try:
            polled = await self.api.get_pod(pod_id)
        except Exception as exc:  # noqa: BLE001 - API protocol raises arbitrary errors
            logger.warning("get_pod during terminate check failed: %s", safe_error_summary(exc))
            return None
        return polled is None or polled.desired_status == "TERMINATED"

    async def _terminate_confirmed(self, pod_id: str) -> None:
        """terminate_pod with retry/backoff (PM-09), then poll until the pod is gone.

        Gone means POSITIVE evidence: a successful ``get_pod`` returning no pod / TERMINATED.
        A "not found" error from terminate is never trusted on its own (a GraphQL message such as
        ``Field "podId" not found`` once meant the pod kept billing): it is verified by a query,
        and if the pod is still present it counts as a failed attempt. Raises
        ``PodDownFailedError`` if the pod is never confirmed gone.
        """
        last: Exception | None = None
        accepted = False
        for attempt in range(self.terminate_attempts):
            try:
                await self.api.terminate_pod(pod_id)
            except Exception as exc:  # noqa: BLE001 - API protocol raises arbitrary errors
                if _is_not_found(exc) and await self._is_gone(pod_id):
                    return
                last = exc
                logger.warning(
                    "terminate_pod attempt %d/%d failed: %s",
                    attempt + 1,
                    self.terminate_attempts,
                    safe_error_summary(exc),
                )
                if attempt + 1 < self.terminate_attempts:
                    await self._sleep(self.terminate_backoff_s * (2**attempt))
                continue
            accepted = True
            break
        if not accepted:
            raise PodDownFailedError(
                f"terminate_pod({pod_id}) failed after {self.terminate_attempts} attempts: "
                f"{safe_error_summary(last) if last else 'unknown'}"
            ) from last

        for _ in range(self.down_poll_attempts):
            if await self._is_gone(pod_id):
                return
            await self._sleep(self.poll_interval_s)
        raise PodDownFailedError(
            f"pod {pod_id} still present after terminate (poll window exhausted)"
        )

    async def _sweep_by_name(
        self,
        session: PodSession,
        reason: str,
        *,
        relists: int = 1,
        interval_s: float = 0.0,
        keep_marker: bool = False,
    ) -> list[str]:
        """Terminate every pod carrying EXACTLY this session's managed name.

        Needed when ``create_pod`` fails ambiguously (e.g. ReadTimeout after RunPod created the
        pod): no pod id was returned, so the name is the only handle (PM-03). RunPod may commit
        the pod AFTER the failed response, so after an ambiguous error the name is re-listed
        ``relists`` times ``interval_s`` apart; the ``name=`` marker stays until the loop ends
        (and is kept after a cancel, so ``reap`` / the next ``up()`` can still clean up).
        """
        key = f"name={session.pod_name}"
        self._marker_add(key, session, reason)
        swept: list[str] = []
        for attempt in range(max(1, relists)):
            pods = await self.api.list_pods()
            for pod in pods:
                if pod.name != session.pod_name or _is_protected(pod, self.config):
                    continue
                self._marker_add(f"pod_id={pod.pod_id}", session, reason)
                await self._terminate_confirmed(pod.pod_id)
                self._marker_remove(f"pod_id={pod.pod_id}")
                swept.append(pod.pod_id)
            if swept:
                break
            if attempt + 1 < relists:
                await self._sleep(interval_s)
        if not keep_marker:
            self._marker_remove(key)
        return swept

    async def _terminate_same_name_duplicates(self, session: PodSession) -> None:
        """After a successful up(): remove any OTHER pod with this exact name (never protected,
        never one held live by another session). Best effort: failures are logged, not raised."""
        try:
            for pod in await self.api.list_pods():
                if (
                    pod.name != session.pod_name
                    or pod.pod_id == session.pod_id
                    or _is_protected(pod, self.config)
                    or any(
                        self._is_session_live(sid)
                        for sid in self._session_ids_for_pod(pod)
                        if sid != session.session_id  # our own hold must not shield a twin
                    )
                ):
                    continue
                logger.warning("terminating duplicate pod %s named %s", pod.pod_id, pod.name)
                self._marker_add(f"pod_id={pod.pod_id}", session, "duplicate_name")
                await self._terminate_confirmed(pod.pod_id)
                self._marker_remove(f"pod_id={pod.pod_id}")
        except Exception:  # noqa: BLE001 - never fail a good up(); the marker/reap remain
            logger.exception("duplicate-name sweep failed for %s", session.pod_name)

    async def _cleanup_after_failed_up(
        self,
        session: PodSession,
        reason: str,
        *,
        relists: int = 1,
        keep_marker: bool = False,
    ) -> bool:
        """Best-effort teardown of whatever ``up()`` created; never raises.

        Returns True only when the pod(s) are confirmed gone (safe to try another GPU choice).
        """
        try:
            if session.pod_id:
                await self.down(session, reason=reason)
            else:
                await self._run_to_completion(
                    self._sweep_by_name(
                        session,
                        reason,
                        relists=relists,
                        interval_s=self.ambiguous_relist_interval_s,
                        keep_marker=keep_marker,
                    )
                )
                session.state = PodState.FAILED
                session.ended_at = utc_now()
                session.end_reason = reason
                session.ended_at_source = "down"
                self._append_event_safe(session, "failed")
            return True
        except Exception, asyncio.CancelledError:
            logger.exception(
                "cleanup after failed up() did NOT confirm termination for session %s; "
                "pending_down marker retained (run `pod_cli.py reap --yes`)",
                session.session_id,
            )
            return False

    # -- up ---------------------------------------------------------------------------------------

    async def up(
        self,
        *,
        min_remaining_s: int = 300,
        hold: bool = False,
        allow_provisional: bool = False,
    ) -> PodSession:
        """Adopt a healthy matching managed pod or create a fresh one (see ``_up_locked``).

        While ``up()`` runs, the session is held live (flock + heartbeat) so a concurrent
        ``reap`` in another process cannot kill a pod that is still booting. On return the hold
        is released unless ``hold=True`` (caller then owns it and must call ``release()``).
        """
        if self.ssh_pubkey_error is not None:
            # Before ANY API call: a pod with no usable SSH key is unreachable but billing.
            raise SshPubkeyError(self.ssh_pubkey_error)
        if self.config.image_status != "accepted":
            if not allow_provisional:
                raise ProvisionalImageError(
                    f"refusing to create a pod: image_status="
                    f"{self.config.image_status!r}; "
                    f"{provisional_warning(self.config.image_status)} "
                    "Pass allow_provisional=True (CLI: --allow-provisional-image) to override."
                )
            logger.warning(
                "PROVISIONAL IMAGE OVERRIDE: %s", provisional_warning(self.config.image_status)
            )
        before = set(self._held)
        session: PodSession | None = None
        try:
            session = await self._up_locked(min_remaining_s=min_remaining_s)
            return session
        finally:
            for sid in set(self._held) - before:
                if not (hold and session is not None and sid == session.session_id):
                    self.release(sid)

    async def _up_locked(self, *, min_remaining_s: int) -> PodSession:
        """Adopt a healthy matching managed pod or create a fresh one under flock (spec 3.2).

        Everything after the create call is wrapped: ANY ``BaseException`` (transient API error
        while polling, Ctrl-C, ``CancelledError``, journal failure) terminates the just-created
        pod (marker written first) before re-raising, so a pod is never left billing unowned.
        """
        validate_image_ref(self.config.image_ref)  # before ANY API call (H4)
        self.check_pending_down_warning()

        with self._exclusive_pod_lock():
            existing_pods = await self.api.list_pods()
            for pod in existing_pods:
                if _is_protected(pod, self.config):
                    continue
                if not is_managed_pod_name(pod.name):
                    continue
                if self._pod_is_live(pod):
                    continue  # another live process owns it: never adopt, never terminate
                if self._can_adopt(pod, min_remaining_s=min_remaining_s):
                    sid = str(uuid.uuid4())
                    # The pod's REAL deadline (createdAt-anchored), not now + worst-case.
                    deadline = self._real_deadline_epoch(pod)
                    assert deadline is not None  # _can_adopt() guarantees an anchor
                    session = PodSession(
                        session_id=sid,
                        pod_name=pod.name,
                        pod_id=pod.pod_id,
                        state=PodState.READY,
                        gpu_type_id=pod.gpu_type_id,
                        price_per_hr=pod.cost_per_hr,
                        cap_usd=self.config.session_cap_usd,
                        deadline_epoch=deadline,
                        created_at_api=pod.created_at or utc_now(),
                        public_ip=pod.public_ip,
                        ssh_port=pod.ssh_port,
                    )
                    await self.hold(sid)
                    self._append_session_event(session, "adopted")
                    return session
                # Managed pod that fails adoption criteria is terminated (spec 3.2 step 2).
                stale = PodSession(
                    session_id=str(uuid.uuid4()),
                    pod_name=pod.name,
                    pod_id=pod.pod_id,
                    cap_usd=self.config.session_cap_usd,
                    deadline_epoch=0,
                )
                self._marker_add(f"pod_id={pod.pod_id}", stale, "not_adoptable")
                await self._terminate_confirmed(pod.pod_id)
                self._marker_remove(f"pod_id={pod.pod_id}")

            sid = str(uuid.uuid4())
            pod_name = f"{self.config.name_prefix}-{sid.replace('-', '')[:8]}"
            deadline_epoch = compute_deadline_epoch(
                now_epoch=utc_now().timestamp(),
                cap_usd=self.config.session_cap_usd,
                gpu_choices=self.config.gpu_preferences,
            )
            session = PodSession(
                session_id=sid,
                pod_name=pod_name,
                state=PodState.CREATING,
                cap_usd=self.config.session_cap_usd,
                deadline_epoch=deadline_epoch,
            )
            await self.hold(sid)
            self._append_session_event(session, "creating")

            return await self._create_with_fallback(session)

    @staticmethod
    def _create_may_fall_through(exc: Exception) -> bool:
        """Only a CLEAR rejection (no capacity / GraphQL errors body) lets the next GPU be tried.

        Timeouts, transport errors, 5xx and anything unknown are ambiguous: the pod may exist or
        appear a moment later, so a second create could duplicate it.
        """
        if isinstance(exc, NoCapacityError):
            return True
        return isinstance(exc, RunPodAPIError) and exc.status_code is None and exc.definitive

    async def _create_with_fallback(self, session: PodSession) -> PodSession:
        """Try each GPU choice in order (Q6: cheapest >=48GB first), one create per choice.

        Before every retry the previous attempt is torn down by exact name so a timed-out create
        (pod created, response lost) can never be duplicated.
        """
        last_exc: Exception | None = None
        tried: list[str] = []
        for choice in self.config.gpu_preferences:
            tried.append(choice.gpu_type_id)
            # A previous attempt's cleanup released the hold; re-take it for this attempt.
            await self.hold(session.session_id)
            session.pod_id = None
            session.state = PodState.CREATING
            session.ended_at = None
            session.end_reason = None
            session.deadline_epoch = compute_deadline_epoch(
                now_epoch=utc_now().timestamp(),
                cap_usd=self.config.session_cap_usd,
                gpu_choices=self.config.gpu_preferences,
            )
            env: dict[str, str] = {
                "MW_DEADLINE_EPOCH": str(session.deadline_epoch),
                "MW_IDLE_TIMEOUT_S": str(self.config.idle_timeout_s),
                "MW_CAP_USD": str(self.config.session_cap_usd),
            }
            if self.ssh_pubkey:
                env["MW_SSH_PUBKEY"] = self.ssh_pubkey

            try:
                created = await self.api.create_pod(
                    name=session.pod_name,
                    image_name=self.config.image_ref,
                    gpu_type_ids=[choice.gpu_type_id],
                    datacenter_ids=[self.config.datacenter_id],
                    network_volume_id=self.config.network_volume_id,
                    registry_auth_id=self.config.registry_auth_id,
                    container_disk_gb=self.config.container_disk_gb,
                    ports=["22/tcp"],
                    env=env,
                    allowed_cuda_versions=self.config.allowed_cuda_versions,
                )
            except Exception as exc:  # noqa: BLE001 - classified below; never swallowed
                # RunPod may have created the pod even though the call failed (ReadTimeout).
                fall_through = self._create_may_fall_through(exc)
                clean = await self._cleanup_after_failed_up(
                    session,
                    f"create_failed:{type(exc).__name__}",
                    relists=1
                    if isinstance(exc, RunPodAPIError) and exc.definitive
                    else self.ambiguous_relist_attempts,
                )
                last_exc = exc
                if clean and fall_through:
                    continue
                raise
            except BaseException as exc:
                # Ctrl-C / cancel with the request in flight: keep the name= marker.
                await self._cleanup_after_failed_up(
                    session, f"create_failed:{type(exc).__name__}", keep_marker=True
                )
                raise

            session.pod_id = created.pod_id
            try:
                ready = await self._boot_created_pod(session, created, choice)
                await self._terminate_same_name_duplicates(ready)
                return ready
            except (PriceCeilingExceededError, TimeoutError) as exc:
                reason = (
                    "price_ceiling_exceeded"
                    if isinstance(exc, PriceCeilingExceededError)
                    else "boot_timeout"
                )
                clean = await self._cleanup_after_failed_up(session, reason)
                last_exc = exc
                if clean:
                    continue
                raise
            except BaseException as exc:
                await self._cleanup_after_failed_up(session, f"up_failed:{type(exc).__name__}")
                raise

        if isinstance(last_exc, NoCapacityError):
            raise NoCapacityError(
                f"no capacity for any GPU choice (tried {', '.join(tried)})", tried=tried
            ) from last_exc
        assert last_exc is not None
        raise last_exc

    def _check_spec(self, pod: RemotePod, choice: GpuChoice, *, final: bool) -> bool:
        """Verify GPU TYPE id and price against the requested choice (PM-12).

        Returns False when the data is not yet available and ``final`` is False. When ``final``
        (after the first ``get_pod``) missing data raises: fail closed, never fall back to the
        highest ceiling.
        """
        if pod.gpu_type_id is None or pod.cost_per_hr is None:
            if not final:
                return False
            raise PodSpecMismatchError(
                f"pod {pod.pod_id}: GPU type id ({pod.gpu_type_id!r}) or costPerHr "
                f"({pod.cost_per_hr!r}) unavailable; cannot verify the price ceiling"
            )
        if pod.gpu_type_id != choice.gpu_type_id:
            raise PodSpecMismatchError(
                f"pod {pod.pod_id}: got GPU {pod.gpu_type_id!r}, requested {choice.gpu_type_id!r}"
            )
        if pod.cost_per_hr > choice.max_price_per_hr:
            raise PriceCeilingExceededError(
                f"pod {pod.pod_id} ({pod.gpu_type_id}) costPerHr="
                f"{pod.cost_per_hr} exceeds max_price_per_hr={choice.max_price_per_hr}"
            )
        return True

    async def _boot_created_pod(
        self, session: PodSession, created: RemotePod, choice: GpuChoice
    ) -> PodSession:
        assert session.pod_id is not None
        session.gpu_type_id = created.gpu_type_id
        session.price_per_hr = created.cost_per_hr
        session.created_at_api = created.created_at or utc_now()
        session.public_ip = created.public_ip
        session.ssh_port = created.ssh_port

        # PM-12: immediate ceiling check when the create response carries type + price.
        verified = self._check_spec(created, choice, final=False)

        # Wait for RUNNING + publicIp + mapped port 22 within boot_timeout_s. Transient API
        # errors (502, DNS) are retried until the boot deadline, never fatal on their own.
        session.state = PodState.BOOTING
        self._append_session_event(session, "booting")
        boot_deadline = self._clock() + self.config.boot_timeout_s
        missing_polls = 0
        while True:
            polled: RemotePod | None = None
            ok = False
            try:
                polled = await self.api.get_pod(session.pod_id)
                ok = True
            except Exception as exc:  # noqa: BLE001 - API protocol raises arbitrary errors
                logger.warning(
                    "get_pod during boot failed (will retry): %s", safe_error_summary(exc)
                )
            if ok:
                # A successful query that finds no pod (twice in a row, to ride out read-after-
                # write lag) or a terminal status means it was killed (reap, dashboard).
                missing_polls = missing_polls + 1 if polled is None else 0
                if missing_polls >= 2 or (
                    polled is not None and polled.desired_status in ("TERMINATED", "EXITED")
                ):
                    raise PodVanishedError(
                        f"pod {session.pod_id} vanished while booting "
                        f"({'absent' if polled is None else polled.desired_status})"
                    )
            if polled is not None:
                if not verified:
                    # First successful get_pod is the last chance to learn type + price.
                    self._check_spec(polled, choice, final=True)
                    verified = True
                    session.gpu_type_id = polled.gpu_type_id
                    session.price_per_hr = polled.cost_per_hr
                    if polled.created_at is not None:
                        session.created_at_api = polled.created_at
                if polled.desired_status == "RUNNING" and polled.public_ip and polled.ssh_port:
                    session.public_ip = polled.public_ip
                    session.ssh_port = polled.ssh_port
                    session.state = PodState.READY
                    self._append_session_event(session, "ready")
                    return session
            if self._clock() >= boot_deadline:
                raise TimeoutError(
                    f"pod {session.pod_id} did not become RUNNING+SSH within "
                    f"{self.config.boot_timeout_s}s"
                )
            await self._sleep(self.poll_interval_s)

    # -- down ---------------------------------------------------------------------------------------

    async def _down_impl(self, session: PodSession, reason: str) -> None:
        if session.state == PodState.TERMINATED:
            return  # idempotent (PM-08)
        if not session.pod_id:
            await self._sweep_by_name(session, reason)
            session.state = PodState.TERMINATED
            session.ended_at = utc_now()
            session.end_reason = reason
            session.ended_at_source = "down"
            self._append_event_safe(session, "terminated")
            return

        key = f"pod_id={session.pod_id}"
        # Marker FIRST: whatever happens next (cancel, crash, API outage) it is on disk.
        self._marker_add(key, session, reason)
        session.state = PodState.TERMINATING
        self._append_event_safe(session, "terminating")
        try:
            await self._terminate_confirmed(session.pod_id)
        except Exception as exc:
            detail = str(exc) if isinstance(exc, PodDownFailedError) else safe_error_summary(exc)
            raise PodDownFailedError(
                f"failed to terminate pod {session.pod_id}: {detail}. "
                f"Run manually: pipeline.py pod reap --yes --pod {session.pod_id}"
            ) from exc
        self._marker_remove(key)

        kh = self.known_hosts_for(session.session_id)
        if kh.exists():
            kh.unlink()

        session.state = PodState.TERMINATED
        session.ended_at = utc_now()
        session.end_reason = reason
        session.ended_at_source = "down"
        self._append_event_safe(session, "terminated")

    async def down(self, session: PodSession, reason: str) -> None:
        """Terminate ``session``; runs to completion even if the caller is cancelled (PM-10)."""
        try:
            await self._run_to_completion(self._down_impl(session, reason))
        finally:
            if session.state == PodState.TERMINATED:
                self.release(session.session_id)

    async def down_pod(self, pod_id: str, *, force: bool = False) -> None:
        """Terminate ONE managed pod by id (the ``pod_cli down`` backend).

        Refuses protected pods/volumes always, unmanaged pods, unknown ids, and (unless
        ``force``) pods another live session holds. Never touches network volumes.
        """
        pods = await self.api.list_pods()
        pod = next((p for p in pods if p.pod_id == pod_id), None)
        if pod is None:
            raise PodRefusedError(f"pod {pod_id} not found in the account")
        if _is_protected(pod, self.config):
            raise PodRefusedError(f"pod {pod_id} is protected (training pod/volume); never touched")
        if not is_managed_pod_name(pod.name):
            raise PodRefusedError(f"pod {pod_id} ({pod.name!r}) is not a managed mw-comfy pod")
        if not force and self._pod_is_live(pod):
            raise PodRefusedError(f"pod {pod_id} is held live by another session (use --force)")
        orphan = PodSession(
            session_id=str(uuid.uuid4()),
            pod_name=pod.name,
            pod_id=pod.pod_id,
            cap_usd=self.config.session_cap_usd,
            deadline_epoch=0,
        )
        key = f"pod_id={pod.pod_id}"
        self._marker_add(key, orphan, "operator_down")
        await self._run_to_completion(self._terminate_confirmed(pod.pod_id))
        self._marker_remove(key)

    async def status(self) -> list[RemotePod]:
        self.check_pending_down_warning()
        return await self.api.list_pods()

    async def reap(
        self,
        *,
        dry_run: bool = True,
        all_managed: bool = False,
        include_unmanaged: Sequence[str] = (),
    ) -> list[str]:
        """Global kill switch: terminate unmanaged-orphan managed pods (never protected ones)."""
        pods = await self.api.list_pods()
        explicit_ids = set(include_unmanaged)
        targets: list[RemotePod] = []

        for pod in pods:
            if _is_protected(pod, self.config):
                continue
            if pod.pod_id in explicit_ids:
                targets.append(pod)
                continue
            if not is_managed_pod_name(pod.name):
                continue
            if not all_managed and self._pod_is_live(pod):
                continue
            targets.append(pod)

        reaped: list[str] = []
        failed: list[str] = []
        for pod in targets:
            if not dry_run:
                key = f"pod_id={pod.pod_id}"
                orphan = PodSession(
                    session_id=str(uuid.uuid4()),
                    pod_name=pod.name,
                    pod_id=pod.pod_id,
                    cap_usd=self.config.session_cap_usd,
                    deadline_epoch=0,
                )
                self._marker_add(key, orphan, "reap")
                try:
                    await self._terminate_confirmed(pod.pod_id)
                except PodDownFailedError:
                    logger.exception("reap could not confirm termination of %s", pod.pod_id)
                    failed.append(pod.pod_id)
                    continue
                self._marker_remove(key)
            reaped.append(pod.pod_id)

        if not dry_run:
            self._prune_marker(pods, set(reaped))
            if failed:
                raise PodDownFailedError(f"reap could not terminate: {', '.join(failed)}")
        return reaped

    def _prune_marker(self, listed: list[RemotePod], just_reaped: set[str]) -> None:
        """Drop marker entries for pods that no longer exist (confirmed absent in ``listed``)."""
        live_ids = {p.pod_id for p in listed} - just_reaped
        live_names = {p.name for p in listed if p.pod_id in live_ids}
        try:
            with self._marker_lock():
                keep: list[str] = []
                for line in self._marker_lines():
                    head = line.split(" ", 1)[0]
                    kind, _, value = head.partition("=")
                    if kind == "pod_id" and value not in live_ids:
                        continue
                    if kind == "name" and value not in live_names:
                        continue
                    keep.append(line)
                self._marker_write(keep)
        except OSError:
            logger.exception("could not prune pending_down marker")

    def budget_remaining_usd(self, session: PodSession, *, now: datetime | None = None) -> float:
        """Wall-clock remaining budget from ``created_at_api`` (NEVER monotonic clock, F16)."""
        if session.price_per_hr is None or session.price_per_hr <= 0.0:
            return session.cap_usd
        cur = now if now is not None else datetime.now(UTC)
        start = session.created_at_api if session.created_at_api is not None else cur
        elapsed_hr = max(0.0, (cur - start).total_seconds() / 3600.0)
        spent = elapsed_hr * session.price_per_hr
        return max(0.0, round(session.cap_usd - spent, 6))

    async def keepalive(
        self,
        session: PodSession,
        ssh: SSHExecProtocol,
        seconds: int,
    ) -> int:
        """Extend ``/run/mw/lease_until`` via SSH, strictly bounded by ``deadline_epoch``."""
        now_ep = int(utc_now().timestamp())
        target = min(session.deadline_epoch, now_ep + max(0, seconds))
        res = await ssh.run(
            [
                REMOTE_PYTHON,
                "-c",
                "import pathlib, sys; pathlib.Path('/run/mw/lease_until').write_text(sys.argv[1])",
                str(target),
            ]
        )
        if res.returncode != 0:
            raise RuntimeError(f"keepalive failed: {res.stderr.strip()}")
        return target

    async def find_outputs(
        self,
        ssh: SSHExecProtocol,
        filename_prefix: str,
        *,
        output_root: str = "/workspace/mw/output",
    ) -> list[OutputRef]:
        """Discover outputs on the volume by deterministic ``filename_prefix`` (A7/F19)."""
        pattern = f"{output_root.rstrip('/')}/{filename_prefix}*.png"
        paths = await ssh.ls_glob(pattern)
        refs: list[OutputRef] = []
        base = output_root.rstrip("/") + "/"
        for full in paths:
            rel = full[len(base) :] if full.startswith(base) else Path(full).name
            p = Path(rel)
            subfolder = "" if str(p.parent) == "." else str(p.parent)
            refs.append(OutputRef(filename=p.name, subfolder=subfolder, type="output"))
        return refs
