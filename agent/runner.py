"""End-to-end file-first recipe runner with resume, pose screen, and short-circuit (Inc 8b)."""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from PIL import Image
from pydantic import BaseModel, ConfigDict

from agent.comfy import (
    ComfyUIExecutionError,
    ComfyUIInterruptedError,
    ComfyUISubmitError,
    ComfyUISubmitNotSentError,
)
from agent.pod.models import OutputRef
from agent.qa import (
    QAReport,
    SkeletonSpec,
    render_openpose,
    screen_skeleton,
    should_short_circuit_stage0,
)
from agent.recipe import (
    InvariantFinding,
    LoraCatalog,
    RenderRecipe,
    StageSpec,
    apply_trigger_words,
    build_stage_workflow,
    check_invariants,
    read_png_size,
    recipe_sha256,
)

logger = logging.getLogger(__name__)

StageState = Literal[
    "planned", "submitting", "submitted", "completed", "downloaded", "qa_done", "failed"
]


class StageOutcomeUnknownError(RuntimeError):
    """Raised on ``--resume`` when a ``submitted`` stage is absent from both /history and disk."""


class RecipeInvariantViolationError(ValueError):
    """Raised when a recipe has one or more unwaived invariant violations."""


class PoseScreenBlockedError(ValueError):
    """Raised when a blocking pre-render pose rule fails without ``pose_screen`` override."""


class InvalidRunIdError(ValueError):
    """``run_id`` is not a safe slug (path separators, '..', empty, too long, ...)."""


class RecipeMismatchError(ValueError):
    """``--resume`` was given a recipe whose sha256 differs from the run's recorded one."""


class _KnownStageFailure(Exception):  # noqa: N818
    """Internal: a previous attempt is known to have FAILED on the server (not unknown)."""


class RunNotFoundError(FileNotFoundError):
    """``--resume`` of a run that has no ``run.json`` (refusing a silent fresh paid run)."""


class RunLockedError(RuntimeError):
    """Another process (or task) owns this run directory's lock."""


class RunAlreadyExistsError(FileExistsError):
    """A fresh run was started with a run_id whose directory already holds a run."""


_RUN_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_UUID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


def _acquire_run_lock(run_dir: Path, rid: str) -> int:
    """Exclusive NON-BLOCKING flock on ``run_dir/.lock``; returns the held fd."""
    fd = os.open(run_dir / ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RunLockedError(
            f"run {rid!r} is owned by another process (lock {run_dir / '.lock'} is held); "
            "refusing to run it twice"
        ) from exc
    except BaseException:
        os.close(fd)
        raise
    return fd


def _has_foreign_files(run_dir: Path) -> bool:
    return any(p.name != ".lock" for p in run_dir.iterdir())


def _release_run_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def validate_run_id(run_id: str) -> str:
    """Accept only a safe slug ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`` (no separators, no '..')."""
    if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
        raise InvalidRunIdError(
            f"invalid run_id {run_id!r}: must match {_RUN_ID_RE.pattern} and not contain '..'"
        )
    return run_id


def _prefix_token(rid: str) -> str:
    """Per-run token inside the SaveImage prefix: the full UUID, else the whole slug.

    A named run id ('agy-batch-1') must not collide with a sibling that shares its first
    8 characters, so non-UUID ids use the full slug (``s-`` marks them).
    """
    return rid if _UUID_RE.match(rid) else f"s-{rid}"


class StageStateFile(BaseModel):
    """Atomic file-first stage state (``<idx>_<name>.stage.json``, spec 4.5, B1)."""

    model_config = ConfigDict(extra="forbid")

    stage_index: int
    stage_name: str
    attempt: int = 1
    state: StageState = "planned"
    prompt_id: str | None = None
    filename_prefix: str
    endpoint_id: str | None = None
    session_id: str | None = None
    client_id: str | None = None
    output_ref: dict[str, str] | None = None
    output_path: str | None = None
    error: str | None = None
    updated_at: str


class RunStateFile(BaseModel):
    """Atomic run manifest written at run start (``output/runs/<run_id>/run.json``, B1)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    recipe_name: str
    recipe_sha256: str
    character_id: str
    wardrobe_mode: str
    pose_id: str | None = None
    experiment: dict[str, str] | None = None
    overrides: list[str]
    created_at: str
    status: Literal["running", "completed", "failed", "aborted", "interrupted"] = "running"
    short_circuited: bool = False


class ComfyRunnerClient(Protocol):
    endpoint_id: str

    async def upload_image(self, path: Path) -> str: ...
    async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str: ...
    async def wait(self, prompt_id: str) -> dict[str, Any]: ...
    async def download(
        self, filename: str, subfolder: str = "", folder_type: str = "output"
    ) -> bytes: ...
    async def find_outputs(
        self, filename_prefix: str, *, client_id: str | None = None
    ) -> list[OutputRef]: ...
    async def find_inflight(self, filename_prefix: str) -> list[str]:
        """prompt_ids queued/running on the server whose SaveImage prefix is ``filename_prefix``."""
        ...


def _now_utc_z() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _durable_replace(path: Path, data: bytes) -> None:
    """tmp + fsync(file) + os.replace + fsync(dir): the state survives a power cut."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    _durable_replace(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _durable_replace(path, data)


class CorruptRunStateError(ValueError):
    """A run.json / stage.json is empty or unparseable (typically a crash mid-write)."""


def _load_state[M: BaseModel](model: type[M], path: Path) -> M:
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:  # pydantic.ValidationError is a ValueError
        raise CorruptRunStateError(
            f"{path} is empty or corrupt ({type(exc).__name__}); inspect or remove it "
            "(the other files in the run directory are untouched)"
        ) from exc


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        logger.warning("could not read %s; continuing with empty meta", path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def _extract_first_image_ref(outputs: dict[str, Any]) -> OutputRef | None:
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        imgs = node_out.get("images")
        if isinstance(imgs, list) and imgs:
            first = imgs[0]
            if isinstance(first, dict) and first.get("filename"):
                return OutputRef(
                    filename=str(first["filename"]),
                    subfolder=str(first.get("subfolder", "")),
                    type=str(first.get("type", "output")),
                )
    return None


def _stage_canvas(
    png_path: Path, stage: StageSpec, fallback: tuple[int, int] | None
) -> tuple[int, int] | None:
    """Real PNG size if readable, else the stage's declared size, else the previous canvas."""
    real = read_png_size(png_path)
    if real is not None:
        return real
    if stage.width is not None and stage.height is not None:
        return (stage.width, stage.height)
    return fallback


REPO_ROOT = Path(__file__).resolve().parent.parent


PREUPLOADED_POSE_PREFIX: Final[str] = "mw_poses/"


ALLOWED_UPLOAD_SUFFIXES: Final[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
UPLOAD_ALLOWLIST_ENV: Final[str] = "MW_UPLOAD_ALLOWLIST"


class UploadRejectedError(ValueError):
    """A local file named by a recipe is not a safe thing to upload to the pod."""


def validate_upload_path(path: Path) -> Path:
    """Resolve symlinks, then require: image suffix, inside the repo root or an allowlisted dir
    (``MW_UPLOAD_ALLOWLIST``, os.pathsep-separated), at most 25 MB, and real image bytes.

    A recipe is data from outside this process: it must not be able to exfiltrate an arbitrary
    local file (an SSH key, a .env) by naming it as a reference or pose image.
    """
    resolved = path.expanduser().resolve()
    if resolved.suffix.lower() not in ALLOWED_UPLOAD_SUFFIXES:
        raise UploadRejectedError(
            f"refusing to upload {resolved.name!r}: suffix {resolved.suffix!r} is not one of "
            f"{sorted(ALLOWED_UPLOAD_SUFFIXES)}"
        )
    roots = [REPO_ROOT.resolve()]
    roots += [
        Path(p).expanduser().resolve()
        for p in os.environ.get(UPLOAD_ALLOWLIST_ENV, "").split(os.pathsep)
        if p.strip()
    ]
    if not any(resolved.is_relative_to(r) for r in roots):
        raise UploadRejectedError(
            f"refusing to upload {resolved}: outside the repo root and the "
            f"{UPLOAD_ALLOWLIST_ENV} allowlist"
        )
    if not resolved.is_file():
        raise UploadRejectedError(f"refusing to upload {resolved}: not a regular file")
    size = resolved.stat().st_size
    if size > MAX_UPLOAD_BYTES:
        raise UploadRejectedError(
            f"refusing to upload {resolved.name!r}: too large ({size} > {MAX_UPLOAD_BYTES} bytes)"
        )
    try:
        with Image.open(resolved) as img:
            img.verify()
    except Exception as exc:  # noqa: BLE001
        raise UploadRejectedError(
            f"refusing to upload {resolved.name!r}: not a valid image ({type(exc).__name__})"
        ) from exc
    return resolved


def _validate_preuploaded_name(name: str) -> str:
    if ".." in name.split("/") or name.startswith("/") or "\\" in name:
        raise UploadRejectedError(f"pre-uploaded image name {name!r} is not a plain server path")
    return name


class ReferenceImageMissingError(FileNotFoundError):
    """A PuLID reference image named by the recipe does not exist locally."""


class ControlNetImageMissingError(ValueError):
    """A ControlNet stage has neither an ``image_name`` nor a skeleton to render one from."""


def resolve_repo_path(raw: Path) -> Path:
    """Resolve a recipe path: absolute as-is, relative against the repo root (never the cwd)."""
    p = raw.expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


async def _upload_pulid_reference(client: ComfyRunnerClient, stage: StageSpec, idx: int) -> str:
    """Upload the stage's PuLID reference; a missing local file is an error, never a skip."""
    spec = stage.pulid
    if spec is None and stage.face_detailer is not None:
        spec = stage.face_detailer.pulid
    if spec is None:
        return ""
    ref_path = resolve_repo_path(spec.reference_image)
    if not ref_path.is_file():
        raise ReferenceImageMissingError(
            f"stage {idx} ({stage.name}): PuLID reference image not found: {ref_path} "
            f"(recipe value {str(spec.reference_image)!r}; relative paths resolve against "
            f"{REPO_ROOT})"
        )
    return await client.upload_image(validate_upload_path(ref_path))


async def _controlnet_image_name(
    client: ComfyRunnerClient,
    stage: StageSpec,
    idx: int,
    *,
    skeleton: SkeletonSpec | None,
    pose_png_path: Path,
) -> str:
    """Server-side name of the ControlNet pose image ('' when the stage has no ControlNet).

    * ``image_name`` is an existing local file -> upload it, use the returned server name.
    * ``image_name`` is not a local file -> pass it through UNCHANGED (a name pre-uploaded to
      the server, e.g. ``mw_poses/mw_<hash>.png``).
    * no ``image_name`` but a skeleton spec -> render the OpenPose PNG, upload it.
    """
    cn = stage.controlnet
    if cn is None:
        return ""

    async def _from_skeleton(spec: SkeletonSpec) -> str:
        pose_png_path.parent.mkdir(parents=True, exist_ok=True)
        render_openpose(spec).save(pose_png_path, format="PNG")
        return await client.upload_image(pose_png_path)

    if cn.image_name:
        candidate = resolve_repo_path(Path(cn.image_name))
        if candidate.is_file():
            return await client.upload_image(validate_upload_path(candidate))
        if cn.image_name.startswith(PREUPLOADED_POSE_PREFIX):
            return _validate_preuploaded_name(
                cn.image_name
            )  # already on the server (agy pre-uploads); pass through
        if skeleton is not None:
            # Same pose for the screen, the pose metric and the conditioning.
            return await _from_skeleton(skeleton)
        raise ControlNetImageMissingError(
            f"stage {idx} ({stage.name}): controlnet image_name {cn.image_name!r} is neither an "
            f"existing local file nor a pre-uploaded '{PREUPLOADED_POSE_PREFIX}...' name, and the "
            "recipe has no skeleton to render a pose from"
        )
    # The schema requires exactly one of image_name / image_path.
    if cn.image_path is not None:
        local = resolve_repo_path(Path(cn.image_path))
        if local.is_file():
            return await client.upload_image(validate_upload_path(local))
    raise ControlNetImageMissingError(
        f"stage {idx} ({stage.name}): controlnet image_path {str(cn.image_path)!r} does not "
        "exist (a skeleton never silently replaces a missing image_path)"
    )


def _mark_failed(st: StageStateFile, path: Path, message: str) -> None:
    st.state = "failed"
    st.error = message
    st.updated_at = _now_utc_z()
    _atomic_write_json(path, st.model_dump(mode="json"))


async def _recover_output(
    client: ComfyRunnerClient, state: StageStateFile, idx: int, stage_name: str
) -> OutputRef | None:
    """Find the output of a previously started attempt WITHOUT submitting anything.

    Order: stored output ref, /history+/queue by prompt_id (waits if still running),
    /history + disk by the deterministic filename_prefix, then /queue by prefix (covers a
    submit whose response was lost). Returns None only for ``planned`` (the POST had not begun,
    so nothing can exist). Every other state with no trace raises ``StageOutcomeUnknownError``:
    resubmitting could queue the same job twice.
    """
    if state.output_ref:
        return OutputRef(
            filename=state.output_ref["filename"],
            subfolder=state.output_ref.get("subfolder", ""),
            type=state.output_ref.get("type", "output"),
        )
    if state.prompt_id:
        try:
            ref = _extract_first_image_ref(await client.wait(state.prompt_id))
            if ref is not None:
                return ref
        except (ComfyUIExecutionError, ComfyUIInterruptedError) as exc:
            raise _KnownStageFailure(f"{type(exc).__name__}: {exc}") from exc
        except Exception:  # noqa: BLE001
            logger.warning(
                "stage %d (%s): wait(%s) failed during resume; falling back to prefix lookup",
                idx,
                stage_name,
                state.prompt_id,
                exc_info=True,
            )
    found = await client.find_outputs(state.filename_prefix, client_id=state.client_id)
    if found:
        return found[0]
    for pid in await client.find_inflight(state.filename_prefix):
        try:
            ref = _extract_first_image_ref(await client.wait(pid))
            if ref is not None:
                return ref
        except (ComfyUIExecutionError, ComfyUIInterruptedError) as exc:
            raise _KnownStageFailure(f"{type(exc).__name__}: {exc}") from exc
        except Exception:  # noqa: BLE001
            logger.warning(
                "stage %d (%s): wait(%s) of in-flight prompt failed",
                idx,
                stage_name,
                pid,
                exc_info=True,
            )
    if state.state == "planned":
        return None
    raise StageOutcomeUnknownError(
        f"stage {idx} ({stage_name}) is in state {state.state!r} (prompt_id={state.prompt_id!r}, "
        f"client_id={state.client_id!r}, prefix={state.filename_prefix!r}) but no output or "
        "in-flight prompt was found in /history, /queue or on disk, so the outcome is unknown: "
        "refusing blind resubmit. What to do: (1) check the pod's ComfyUI "
        f"/queue and /history (and its output folder) for prefix {state.filename_prefix!r}; "
        "(2) if the job is running or finished, re-run with --resume --run-id <id> and it will "
        "be picked up; (3) if you have confirmed nothing is running or saved, re-run with "
        "--resume --run-id <id> --abandon-unknown-stage to mark this attempt failed and retry "
        "it as the next attempt"
    )


DEFAULT_QA_TIMEOUT_S: Final[float] = 120.0


async def _run_qa_hook(
    qa_hook: Callable[[Path, int], Awaitable[QAReport | None]],
    png_path: Path,
    idx: int,
    meta: dict[str, Any],
    meta_json_path: Path,
    timeout_s: float | None = DEFAULT_QA_TIMEOUT_S,
) -> QAReport | None:
    """Run the QA hook; QA failure NEVER fails the render (recorded in meta, then continue)."""
    report: QAReport | None = None
    try:
        report = await asyncio.wait_for(qa_hook(png_path, idx), timeout=timeout_s)
        meta["qa"] = (
            {"overall": report.overall, "errors": list(report.errors)}
            if report is not None
            else {"overall": None, "errors": []}
        )
    except TimeoutError:
        logger.warning("QA for stage %d timed out after %ss; render continues", idx, timeout_s)
        meta["qa"] = {"overall": "incomplete", "errors": ["qa_timeout"]}
    except Exception as exc:  # noqa: BLE001
        logger.exception("QA hook failed for stage %d; render continues", idx)
        meta["qa"] = {"overall": "incomplete", "errors": [f"{type(exc).__name__}: {exc}"]}
    _atomic_write_json(meta_json_path, meta)
    return report


async def run_recipe(
    recipe: RenderRecipe,
    *,
    template: dict[str, Any],
    catalog: LoraCatalog,
    client: ComfyRunnerClient,
    output_root: Path,
    seed: int,
    run_id: str | None = None,
    session_id: str | None = None,
    skeleton: SkeletonSpec | None = None,
    resume: bool = False,
    continue_on_identity_fail: bool = False,
    current_reference_sha256: str | None = None,
    qa_hook: Callable[[Path, int], Awaitable[QAReport | None]] | None = None,
    experiments: Mapping[str, Any] | None = None,
    abandon_unknown_stage: bool = False,
    can_short_circuit: bool = True,
    qa_timeout_s: float | None = DEFAULT_QA_TIMEOUT_S,
    qa_skipped_missing: list[str] | None = None,
) -> RunStateFile:
    """Execute ``recipe`` stage-by-stage with atomic state files, resume, and QA hooks."""
    rid = validate_run_id(run_id).lower() if run_id is not None else str(uuid.uuid4())
    run_token = _prefix_token(rid)

    # 1. Invariant check (fail fast before touching GPU). ``experiments`` (the registry) makes
    # an unknown experiment id / arm a violation (M11).
    findings = check_invariants(recipe, catalog, experiments=experiments)
    violations = [f for f in findings if f.level == "violation"]
    if violations:
        details = "; ".join(f"{v.key}: {v.message}" for v in violations)
        raise RecipeInvariantViolationError(f"recipe invariant violation(s): {details}")

    # 2. Pre-render pose screen (only aspect_match + frame_margin block; override 'pose_screen').
    if skeleton is not None and "pose_screen" not in recipe.overrides:
        s0 = recipe.stages[0]
        if s0.width is not None and s0.height is not None:
            screen = screen_skeleton(skeleton, render_width=s0.width, render_height=s0.height)
            if screen.blocking_failed:
                msgs = [
                    f"{r.rule}: {r.message}"
                    for r in screen.rules.values()
                    if r.blocking and r.status == "fail"
                ]
                raise PoseScreenBlockedError("; ".join(msgs))

    run_dir = output_root / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = _acquire_run_lock(run_dir, rid)
    try:
        return await _run_locked(
            recipe,
            findings=findings,
            template=template,
            catalog=catalog,
            client=client,
            seed=seed,
            rid=rid,
            run_token=run_token,
            run_dir=run_dir,
            session_id=session_id,
            skeleton=skeleton,
            resume=resume,
            continue_on_identity_fail=continue_on_identity_fail,
            current_reference_sha256=current_reference_sha256,
            qa_hook=qa_hook,
            abandon_unknown_stage=abandon_unknown_stage,
            can_short_circuit=can_short_circuit,
            qa_timeout_s=qa_timeout_s,
            qa_skipped_missing=qa_skipped_missing,
        )
    finally:
        _release_run_lock(lock_fd)


async def _run_locked(
    recipe: RenderRecipe,
    *,
    findings: list[InvariantFinding],
    template: dict[str, Any],
    catalog: LoraCatalog,
    client: ComfyRunnerClient,
    seed: int,
    rid: str,
    run_token: str,
    run_dir: Path,
    session_id: str | None,
    skeleton: SkeletonSpec | None,
    resume: bool,
    continue_on_identity_fail: bool,
    current_reference_sha256: str | None,
    qa_hook: Callable[[Path, int], Awaitable[QAReport | None]] | None,
    abandon_unknown_stage: bool,
    can_short_circuit: bool,
    qa_timeout_s: float | None,
    qa_skipped_missing: list[str] | None,
) -> RunStateFile:
    """Body of ``run_recipe`` once the per-run lock is held."""
    run_json_path = run_dir / "run.json"
    sha = recipe_sha256(recipe)
    existing_run: RunStateFile | None = None
    if run_json_path.exists():
        existing_run = _load_state(RunStateFile, run_json_path)
    if resume and existing_run is None:
        raise RunNotFoundError(
            f"--resume of run {rid!r}: {run_json_path} does not exist; refusing to start a fresh "
            "(billed) run under --resume. Check --run-id and --output-root."
        )
    if resume and existing_run is not None:
        if existing_run.recipe_sha256 != sha:
            raise RecipeMismatchError(
                f"--resume of run {rid!r} with a different recipe: run.json has "
                f"recipe_sha256={existing_run.recipe_sha256[:12]}..., this recipe is {sha[:12]}...; "
                "refusing to mix stages from two recipes"
            )
        if existing_run.short_circuited and not continue_on_identity_fail:
            logger.info("run %s was short-circuited at stage 0; not resuming stage 1+", rid)
            return existing_run
    elif not resume and _has_foreign_files(run_dir):
        raise RunAlreadyExistsError(
            f"run directory {run_dir} already exists and is not empty; pass --resume to continue "
            "it or choose another --run-id (a fresh run never overwrites an old run's files)"
        )

    run_manifest = RunStateFile(
        run_id=rid,
        recipe_name=recipe.recipe_name,
        recipe_sha256=sha,
        character_id=recipe.character_id,
        wardrobe_mode=recipe.wardrobe_mode,
        pose_id=recipe.pose_id,
        experiment=recipe.experiment.model_dump(mode="json") if recipe.experiment else None,
        overrides=sorted(recipe.overrides),
        created_at=existing_run.created_at if (resume and existing_run) else _now_utc_z(),
        status="running",
        short_circuited=False,
    )
    _atomic_write_json(run_json_path, run_manifest.model_dump(mode="json"))

    prev_output_path: Path | None = None
    # Canvas of the image an img2img stage refines: the last txt2img stage's declared size,
    # overridden by the real PNG dimensions once a stage output exists.
    prev_size: tuple[int, int] | None = None
    waived_invariants = sorted({f.key for f in findings if f.waived})

    async def _qa_step(
        idx: int,
        png_path: Path,
        st: StageStateFile,
        stage_json_path: Path,
        meta: dict[str, Any],
        meta_json_path: Path,
    ) -> bool:
        """Run QA for one stage; True when the stage-0 identity short-circuit fired (C3, ID-06)."""
        assert qa_hook is not None
        qa_report = await _run_qa_hook(qa_hook, png_path, idx, meta, meta_json_path, qa_timeout_s)
        st.state = "qa_done"
        st.updated_at = _now_utc_z()
        _atomic_write_json(stage_json_path, st.model_dump(mode="json"))
        if (
            idx == 0
            and qa_report is not None
            and "identity" in qa_report.metrics
            and should_short_circuit_stage0(
                qa_report.metrics["identity"],
                current_reference_sha256=current_reference_sha256,
                continue_on_identity_fail=continue_on_identity_fail,
            )
        ):
            run_manifest.short_circuited = True
            run_manifest.status = "aborted"
            _atomic_write_json(run_json_path, run_manifest.model_dump(mode="json"))
            return True
        return False

    qa_tasks: list[asyncio.Task[bool]] = []
    qa_lock = asyncio.Lock()

    async def _qa_in_background(
        idx: int,
        png_path: Path,
        st: StageStateFile,
        stage_json_path: Path,
        meta: dict[str, Any],
        meta_json_path: Path,
    ) -> bool:
        async with qa_lock:
            return await _qa_step(idx, png_path, st, stage_json_path, meta, meta_json_path)

    async def _settle_qa_tasks(*, cancel: bool) -> None:
        for task in qa_tasks:
            if cancel:
                task.cancel()
        await asyncio.gather(*qa_tasks, return_exceptions=True)

    try:
        for idx, stage in enumerate(recipe.stages):
            prefix = f"{idx}_{stage.name}"
            stage_json_path = run_dir / f"{prefix}.stage.json"
            wf_json_path = run_dir / f"{prefix}.workflow.json"
            meta_json_path = run_dir / f"{prefix}.meta.json"
            png_path = run_dir / f"{prefix}.png"

            existing_state: StageStateFile | None = None
            if resume and stage_json_path.exists():
                existing_state = _load_state(StageStateFile, stage_json_path)

            # Resume fast-path: already downloaded / qa_done -> skip cleanly.
            if (
                existing_state is not None
                and existing_state.state in ("downloaded", "qa_done")
                and png_path.exists()
            ):
                prev_output_path = png_path
                prev_size = _stage_canvas(png_path, stage, prev_size)
                if existing_state.state == "downloaded" and qa_hook is not None:
                    # Crashed between download and QA: catch the QA up (meta is written before
                    # the 'downloaded' state, so it exists).
                    meta_prev = _read_json_dict(meta_json_path)
                    if await _qa_step(
                        idx, png_path, existing_state, stage_json_path, meta_prev, meta_json_path
                    ):
                        return run_manifest
                continue

            attempt = 1
            recovered_ref: OutputRef | None = None
            st: StageStateFile | None = None
            if existing_state is not None and existing_state.state == "failed":
                # A recorded failure: retry under a NEW attempt (and so a new filename_prefix)
                # so find_outputs can never return a stale failed-attempt output.
                attempt = existing_state.attempt + 1
            elif existing_state is not None:
                # planned / submitting / submitted / completed (or downloaded with the PNG lost):
                # the previous attempt may have reached the server. Look BEFORE submitting.
                attempt = existing_state.attempt
                try:
                    recovered_ref = await _recover_output(client, existing_state, idx, stage.name)
                except _KnownStageFailure as failure:
                    _mark_failed(existing_state, stage_json_path, str(failure))
                    attempt = existing_state.attempt + 1
                    recovered_ref = None
                except StageOutcomeUnknownError:
                    if not abandon_unknown_stage:
                        raise
                    # The operator confirmed nothing is running; _recover_output just re-checked
                    # /queue, /history and disk and found no trace.
                    _mark_failed(
                        existing_state, stage_json_path, "abandoned: outcome unknown (operator)"
                    )
                    attempt = existing_state.attempt + 1
                    recovered_ref = None
                if recovered_ref is not None:
                    st = existing_state

            # Per-attempt random nonce, persisted in the 'planned' state BEFORE any submit: the
            # prefix is unique to this attempt, so a reused run_id (or another output root on the
            # same pod) can never collide with, or adopt, someone else's <prefix>_00001_.png.
            det_prefix = f"mw/{run_token}_{idx}_{attempt}_{uuid.uuid4().hex[:8]}"
            started_at = _now_utc_z()
            gpu_seconds: float | None = None
            triggers_prepended: list[str] = []
            trigger_not_applied: list[str] = []

            recovered_from_server = recovered_ref is not None
            if recovered_ref is None:
                # Fresh execution: planned -> submitting -> submitted -> completed -> downloaded.
                st = StageStateFile(
                    stage_index=idx,
                    stage_name=stage.name,
                    attempt=attempt,
                    state="planned",
                    filename_prefix=det_prefix,
                    endpoint_id=client.endpoint_id,
                    session_id=session_id,
                    updated_at=_now_utc_z(),
                )
                _atomic_write_json(stage_json_path, st.model_dump(mode="json"))

                input_image_name = ""
                if stage.kind == "img2img":
                    if prev_output_path is None:
                        raise RuntimeError(f"img2img stage {idx} has no prior stage output")
                    input_image_name = await client.upload_image(prev_output_path)

                pulid_ref_name = await _upload_pulid_reference(client, stage, idx)
                controlnet_image_name = await _controlnet_image_name(
                    client,
                    stage,
                    idx,
                    skeleton=skeleton,
                    pose_png_path=run_dir / f"{prefix}.pose.png",
                )

                wf, triggers_prepended, trigger_not_applied = build_stage_workflow(
                    template,
                    stage,
                    seed=seed,
                    catalog=catalog,
                    input_image_name=input_image_name,
                    pulid_ref_image_name=pulid_ref_name,
                    controlnet_image_name=controlnet_image_name,
                    filename_prefix=det_prefix,
                    input_size=prev_size if stage.kind == "img2img" else None,
                )
                _atomic_write_json(wf_json_path, wf)

                # Persist the intent (with a client-generated correlation id) BEFORE the POST: a
                # crash or an unknown-outcome submit leaves 'submitting', which resume treats as
                # "may be on the server" and never blindly resubmits.
                started_at = _now_utc_z()
                t0 = time.monotonic()
                st.state = "submitting"
                st.client_id = str(uuid.uuid4())
                st.updated_at = _now_utc_z()
                _atomic_write_json(stage_json_path, st.model_dump(mode="json"))
                try:
                    prompt_id = await client.submit(wf, client_id=st.client_id)
                except ComfyUISubmitNotSentError as exc:
                    # The request never left this machine: nothing queued, safe to retry.
                    _mark_failed(st, stage_json_path, f"submit not sent: {exc}")
                    raise
                except ComfyUISubmitError as exc:
                    # Rejected by validation: provably not queued, safe to retry as a new attempt.
                    _mark_failed(st, stage_json_path, f"submit rejected: {exc}")
                    raise
                st.state = "submitted"
                st.prompt_id = prompt_id
                st.updated_at = _now_utc_z()
                _atomic_write_json(stage_json_path, st.model_dump(mode="json"))

                try:
                    outputs = await client.wait(prompt_id)
                except (ComfyUIExecutionError, ComfyUIInterruptedError) as exc:
                    _mark_failed(st, stage_json_path, f"{type(exc).__name__}: {exc}")
                    raise
                gpu_seconds = round(time.monotonic() - t0, 3)

                out_ref = _extract_first_image_ref(outputs)
                if out_ref is None:
                    found = await client.find_outputs(det_prefix, client_id=st.client_id)
                    out_ref = found[0] if found else None
                if out_ref is None:
                    _mark_failed(st, stage_json_path, "no output image returned by ComfyUI")
                    raise RuntimeError(st.error)
                recovered_ref = out_ref

            assert st is not None
            finished_at = _now_utc_z()
            st.state = "completed"
            st.output_ref = {
                "filename": recovered_ref.filename,
                "subfolder": recovered_ref.subfolder,
                "type": recovered_ref.type,
            }
            st.updated_at = _now_utc_z()
            _atomic_write_json(stage_json_path, st.model_dump(mode="json"))

            img_bytes = await client.download(
                recovered_ref.filename, recovered_ref.subfolder, recovered_ref.type
            )
            _atomic_write_bytes(png_path, img_bytes)

            if recovered_from_server:
                # Recovered stages get the same meta as a fresh one (timings unknown).
                _, _, triggers_prepended, trigger_not_applied = apply_trigger_words(stage, catalog)
            meta: dict[str, Any] = {
                "schema_version": 1,
                "run_id": rid,
                "stage_index": idx,
                "stage_name": stage.name,
                "kind": stage.kind,
                "character_id": recipe.character_id,
                "wardrobe_mode": recipe.wardrobe_mode,
                "pose_id": recipe.pose_id,
                "experiment": run_manifest.experiment,
                "filename_prefix": st.filename_prefix,
                "attempt": attempt,
                "endpoint_id": client.endpoint_id,
                "seed": seed,
                "gpu_seconds": gpu_seconds,
                "started_at": started_at,
                "finished_at": finished_at,
                "recovered": recovered_from_server,
                "triggers_prepended": triggers_prepended,
                "trigger_not_applied": trigger_not_applied,
                "overrides": sorted(recipe.overrides),
                "waived_invariants": waived_invariants,
                "stage_spec": stage.model_dump(mode="json"),
            }
            if qa_hook is None and qa_skipped_missing is not None:
                meta["qa"] = {
                    "status": "skipped_missing_dependencies",
                    "missing": list(qa_skipped_missing),
                }
            _atomic_write_json(meta_json_path, meta)

            st.state = "downloaded"
            st.output_path = str(png_path)
            st.updated_at = _now_utc_z()
            _atomic_write_json(stage_json_path, st.model_dump(mode="json"))

            prev_output_path = png_path
            prev_size = _stage_canvas(png_path, stage, prev_size)

            # Optional QA hook + Stage-0 identity short-circuit (C3, ID-06).
            if qa_hook is not None:
                if can_short_circuit:
                    if await _qa_step(idx, png_path, st, stage_json_path, meta, meta_json_path):
                        return run_manifest
                else:
                    # No short-circuit is possible, so QA cannot change what runs next: do it in
                    # the background and keep the GPU busy. QA tasks are serialised (heavy models).
                    qa_tasks.append(
                        asyncio.create_task(
                            _qa_in_background(
                                idx, png_path, st, stage_json_path, meta, meta_json_path
                            )
                        )
                    )

        await _settle_qa_tasks(cancel=False)
        run_manifest.status = "completed"
        _atomic_write_json(run_json_path, run_manifest.model_dump(mode="json"))
        return run_manifest
    except Exception:
        await _settle_qa_tasks(cancel=True)
        run_manifest.status = "failed"
        _atomic_write_json(run_json_path, run_manifest.model_dump(mode="json"))
        raise
    except BaseException:
        for task in qa_tasks:
            task.cancel()
        # KeyboardInterrupt / SystemExit / CancelledError: never leave 'running' behind.
        run_manifest.status = "interrupted"
        _atomic_write_json(run_json_path, run_manifest.model_dump(mode="json"))
        raise
