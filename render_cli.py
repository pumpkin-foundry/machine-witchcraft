"""CLI entry point for ``pipeline.py render`` (Inc 8b)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any, TextIO

from agent.comfy import ComfyUIClient
from agent.pod.models import OutputRef
from agent.qa import SkeletonSpec, sha256_file
from agent.qa.run import (
    identity_short_circuit_possible,
    make_qa_hook,
    qa_missing_dependencies,
)
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, RenderRecipe, load_lora_catalog
from agent.runner import resolve_repo_path, run_recipe

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_WORKFLOW = _REPO_ROOT / "configs" / "flux_api_pod.json"
_DEFAULT_OUTPUT = _REPO_ROOT / "output"
_DEFAULT_EXPERIMENTS = _REPO_ROOT / "configs" / "experiments.json"


def inflight_prompt_ids(queue: dict[str, Any], filename_prefix: str) -> list[str]:
    """Match /queue entries (``[number, prompt_id, graph, ...]``) by SaveImage filename_prefix."""
    out: list[str] = []
    for bucket in ("queue_running", "queue_pending"):
        for entry in queue.get(bucket) or []:
            if not (isinstance(entry, list) and len(entry) > 2 and isinstance(entry[2], dict)):
                continue
            for node in entry[2].values():
                inputs = node.get("inputs") if isinstance(node, dict) else None
                if (
                    isinstance(node, dict)
                    and node.get("class_type") == "SaveImage"
                    and isinstance(inputs, dict)
                    and inputs.get("filename_prefix") == filename_prefix
                ):
                    out.append(str(entry[1]))
                    break
    return out


def _entry_client_id(entry: dict[str, Any]) -> str | None:
    """``client_id`` the prompt was queued with (history ``prompt[3]`` is ``extra_data``)."""
    prompt = entry.get("prompt")
    if isinstance(prompt, list) and len(prompt) > 3 and isinstance(prompt[3], dict):
        cid = prompt[3].get("client_id")
        return str(cid) if cid is not None else None
    return None


def outputs_matching_prefix(
    history: dict[str, Any], filename_prefix: str, *, client_id: str | None = None
) -> list[OutputRef]:
    """Image outputs in a /history body whose saved name is ``<prefix>_<counter>_.<ext>``.

    ``prefix + '_'`` followed by a digit, so prefix ``mw/ab_0_1`` never matches attempt 10
    (``mw/ab_0_10_00001_.png``).
    """
    found: list[OutputRef] = []
    for entry in history.values():
        outputs = entry.get("outputs") if isinstance(entry, dict) else None
        if not isinstance(outputs, dict):
            continue
        if client_id is not None and _entry_client_id(entry) != client_id:
            continue  # queued by someone else (e.g. a reused run_id)
        for node_out in outputs.values():
            images = node_out.get("images") if isinstance(node_out, dict) else None
            for img in images if isinstance(images, list) else []:
                if not (isinstance(img, dict) and img.get("filename")):
                    continue
                subfolder = str(img.get("subfolder", ""))
                full = f"{subfolder}/{img['filename']}" if subfolder else str(img["filename"])
                tail = full[len(filename_prefix) + 1 :]
                if full.startswith(filename_prefix + "_") and tail[:1].isdigit():
                    found.append(
                        OutputRef(
                            filename=str(img["filename"]),
                            subfolder=subfolder,
                            type=str(img.get("type", "output")),
                        )
                    )
    return sorted(found, key=lambda r: (r.subfolder, r.filename))


_VIEW_PROBE_COUNT = 3


class _LocalComfyAdapter:
    """Thin adapter bridging ``ComfyUIClient`` to ``ComfyRunnerClient``."""

    def __init__(self, client: ComfyUIClient, endpoint_id: str = "local") -> None:
        self._client = client
        self.endpoint_id = endpoint_id

    async def upload_image(self, path: Path) -> str:
        return await self._client.upload_image(path)

    async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
        return await self._client.submit(workflow, client_id=client_id)

    async def wait(self, prompt_id: str) -> dict[str, Any]:
        return await self._client.wait(prompt_id)

    async def download(
        self, filename: str, subfolder: str = "", folder_type: str = "output"
    ) -> bytes:
        return await self._client.download(filename, subfolder, folder_type)

    async def find_outputs(
        self, filename_prefix: str, *, client_id: str | None = None
    ) -> list[OutputRef]:
        """Outputs saved under ``filename_prefix``: /history first, then /view by name.

        After a ComfyUI restart /history is empty but the files remain on disk, so the
        deterministic SaveImage names (``<prefix>_00001_.png`` ...) are probed through /view.
        """
        refs = outputs_matching_prefix(
            await self._client.history_snapshot(), filename_prefix, client_id=client_id
        )
        if refs:
            return refs
        subfolder, _, base = filename_prefix.rpartition("/")
        probed: list[OutputRef] = []
        for counter in range(1, _VIEW_PROBE_COUNT + 1):
            name = f"{base}_{counter:05d}_.png"
            if await self._client.view_exists(name, subfolder, "output"):
                probed.append(OutputRef(filename=name, subfolder=subfolder, type="output"))
        return probed

    async def find_inflight(self, filename_prefix: str) -> list[str]:
        """prompt_ids in /queue (running or pending) whose SaveImage prefix matches."""
        snapshot = await self._client.queue_snapshot()
        return inflight_prompt_ids(snapshot, filename_prefix)


class SkeletonUnusableError(ValueError):
    """``recipe.skeleton`` is set but cannot be loaded/validated (the pose screen needs it)."""


def load_recipe_skeleton(recipe: RenderRecipe) -> SkeletonSpec | None:
    """Load ``recipe.skeleton`` (SkeletonSpec JSON).

    An unreadable or invalid spec must not silently disable the blocking pose screen: it
    refuses the render, unless the recipe explicitly waives the screen with the
    ``pose_screen`` override (then it is logged and ignored).
    """
    if recipe.skeleton is None:
        return None
    path = resolve_repo_path(recipe.skeleton)
    try:
        return SkeletonSpec.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if "pose_screen" in recipe.overrides:
            logger.warning(
                "recipe skeleton %s unusable (%s); pose_screen override: ignoring", path, exc
            )
            return None
        raise SkeletonUnusableError(
            f"recipe skeleton {path} cannot be loaded or validated ({type(exc).__name__}); "
            "fix it or waive the screen with the 'pose_screen' override"
        ) from exc


def load_experiments(path: Path = _DEFAULT_EXPERIMENTS) -> dict[str, Any] | None:
    """Experiment registry for the unknown-experiment/arm invariant; None if unreadable."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        logger.warning("experiment registry %s unreadable; experiment ids unchecked", path)
        return None
    return raw if isinstance(raw, dict) else None


def qa_reference(recipe: RenderRecipe) -> tuple[Path | None, str | None]:
    """Identity reference image of stage 0 (``pulid.reference_image``) and its sha256."""
    pulid = recipe.stages[0].pulid
    if pulid is None:
        return None, None
    ref = resolve_repo_path(pulid.reference_image)
    if not ref.is_file():
        return None, None
    return ref, sha256_file(ref)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_cli.py",
        description="Execute a Phase 1 RenderRecipe with atomic state files and resume support.",
    )
    parser.add_argument("--recipe", required=True, help="Path to RenderRecipe JSON")
    parser.add_argument("--seed", type=int, default=920001)
    parser.add_argument("--workflow", default=str(_DEFAULT_WORKFLOW))
    parser.add_argument("--catalog", default=str(DEFAULT_LORA_CATALOG_PATH))
    parser.add_argument("--output-root", default=str(_DEFAULT_OUTPUT))
    parser.add_argument("--run-id", default=None, help="Explicit run UUID (required with --resume)")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run directory")
    parser.add_argument(
        "--continue-on-identity-fail",
        action="store_true",
        help="Override stage-0 identity short-circuit",
    )
    parser.add_argument(
        "--qa",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="QA each stage PNG. Default 'auto': run only if the optional QA packages import, "
        "else skip with one stderr line. --qa forces it (missing packages -> per-metric "
        "dependency_missing errors); --no-qa disables. QA never fails the render.",
    )
    parser.add_argument(
        "--abandon-unknown-stage",
        action="store_true",
        help="With --resume --run-id: after re-checking /queue and /history once, mark a stage "
        "whose outcome is unknown as failed and retry it (only after confirming nothing runs)",
    )
    parser.add_argument(
        "--qa-timeout",
        type=float,
        default=float(os.environ.get("MW_QA_TIMEOUT_S", "120")),
        help="Seconds one stage's QA may run before it is recorded as incomplete: qa_timeout "
        "(env MW_QA_TIMEOUT_S; the worker thread cannot be killed, it is a daemon thread)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate recipe invariants only")
    return parser


def _emit_manifest(payload: Any, stream: TextIO) -> None:
    """The ONLY thing written to the real stdout: one JSON document on one line."""
    stream.write(json.dumps(payload, sort_keys=True) + "\n")
    stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id")
    if args.abandon_unknown_stage and not (args.resume and args.run_id):
        parser.error("--abandon-unknown-stage requires --resume and --run-id")
    run_id = args.run_id or str(uuid.uuid4())
    run_dir = Path(args.output_root) / "runs" / run_id.lower()
    # agy json.loads() our stdout. Libraries (insightface, onnxruntime, mediapipe...) print to
    # stdout; so everything runs with stdout redirected to stderr and the manifest alone is
    # written to the real stdout at the very end.
    real_stdout = sys.stdout
    code: int
    payload: Any
    try:
        with contextlib.redirect_stdout(sys.stderr):
            code, payload = _main_inner(args, run_id, run_dir)
    except (KeyboardInterrupt, Exception) as exc:
        # ALWAYS leave a manifest, never a bare traceback. Error TYPE only: the message text
        # can carry prompt text.
        interrupted = isinstance(exc, KeyboardInterrupt)
        logger.error("render failed: %s", type(exc).__name__, exc_info=True)
        code = 130 if interrupted else 1
        payload = {
            "status": "interrupted" if interrupted else "failed",
            "run_id": run_id.lower(),
            "run_dir": str(run_dir),
            "error_type": type(exc).__name__,
        }
    _emit_manifest(payload, real_stdout)
    return code


def _main_inner(args: argparse.Namespace, run_id: str, run_dir: Path) -> tuple[int, Any]:
    recipe = RenderRecipe.model_validate_json(Path(args.recipe).read_text(encoding="utf-8"))
    catalog = load_lora_catalog(Path(args.catalog))

    if args.dry_run:
        from agent.recipe import check_invariants

        findings = check_invariants(recipe, catalog, experiments=load_experiments())
        payload = [f.model_dump(mode="json") for f in findings]
        return (1 if any(f.level == "violation" for f in findings) else 0), payload

    template = json.loads(Path(args.workflow).read_text(encoding="utf-8"))

    sys.stderr.write(f"run_id={run_id.lower()} run_dir={run_dir}\n")
    sys.stderr.flush()

    async def _exec() -> dict[str, Any]:
        skeleton = load_recipe_skeleton(recipe)
        reference, reference_sha = qa_reference(recipe)
        qa_skipped: list[str] | None = None
        qa_hook = None
        if args.qa is not False:
            if args.qa is None:
                missing = qa_missing_dependencies(skeleton_present=skeleton is not None)
                if missing:
                    qa_skipped = missing
                    sys.stderr.write(
                        f"[qa] skipped (missing: {', '.join(missing)}); "
                        "pass --qa to force, --no-qa to silence\n"
                    )
            if qa_skipped is None:
                qa_hook = make_qa_hook(
                    mode=recipe.wardrobe_mode,
                    reference=reference,
                    skeleton=skeleton,
                    current_reference_sha256=reference_sha,
                )
        client = ComfyUIClient()
        try:
            manifest = await run_recipe(
                recipe,
                template=template,
                catalog=catalog,
                client=_LocalComfyAdapter(client),
                output_root=Path(args.output_root),
                seed=args.seed,
                run_id=run_id,
                resume=args.resume,
                continue_on_identity_fail=args.continue_on_identity_fail,
                skeleton=skeleton,
                current_reference_sha256=reference_sha,
                qa_hook=qa_hook,
                experiments=load_experiments(),
                abandon_unknown_stage=args.abandon_unknown_stage,
                can_short_circuit=identity_short_circuit_possible(),
                qa_timeout_s=args.qa_timeout,
                qa_skipped_missing=qa_skipped,
            )
            return manifest.model_dump(mode="json")
        finally:
            await client.aclose()

    return 0, asyncio.run(_exec())


if __name__ == "__main__":
    raise SystemExit(main())
