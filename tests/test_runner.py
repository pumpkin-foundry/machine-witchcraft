"""Tests for file-first recipe runner, resume, pose screen, and identity short-circuit (Inc 8b)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import render_cli
from agent.comfy import ComfyUISubmitOutcomeUnknownError
from agent.pod.models import OutputRef
from agent.qa import (
    DEFAULT_THRESHOLDS_PATH,
    MetricResult,
    QAReport,
    SkeletonSpec,
    build_qa_report,
    load_thresholds,
)
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, RenderRecipe, load_lora_catalog
from agent.runner import (
    PoseScreenBlockedError,
    StageOutcomeUnknownError,
    StageStateFile,
    run_recipe,
)
from tests.recipe_helpers import seed_run_json, with_dummy_reference

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = REPO_ROOT / "configs" / "flux_api_pod.json"
H6_RECIPE_PATH = REPO_ROOT / "recipes" / "persona1_two_stage_v1.json"


class FakeComfyRunnerClient:
    def __init__(self, *, endpoint_id: str = "pod_test") -> None:
        self.endpoint_id = endpoint_id
        self.submitted: list[dict[str, Any]] = []
        self.uploads: list[Path] = []
        self.wait_raises: bool = False
        self.disk_outputs: dict[str, list[OutputRef]] = {}
        self.client_ids: list[str | None] = []
        # Server-side queue as the fake sees it: prompt_id -> SaveImage filename_prefix.
        self.queued: dict[str, str] = {}
        self.submit_unknown_once: bool = False
        self.wait_error: Exception | None = None
        self.wait_errors: dict[str, Exception] = {}  # per prompt_id (a lost/failed old prompt)
        self.submit_error: Exception | None = None

    async def upload_image(self, path: Path) -> str:
        self.uploads.append(path)
        return path.name

    async def submit(self, workflow: dict[str, Any], *, client_id: str | None = None) -> str:
        if self.submit_error is not None:
            raise self.submit_error
        self.submitted.append(workflow)
        self.client_ids.append(client_id)
        pid = f"pid_{len(self.submitted)}"
        self.queued[pid] = workflow["9"]["inputs"]["filename_prefix"]
        if self.submit_unknown_once:
            self.submit_unknown_once = False
            raise ComfyUISubmitOutcomeUnknownError("submit outcome unknown (ReadTimeout)")
        return pid

    async def find_inflight(self, filename_prefix: str) -> list[str]:
        return [pid for pid, pfx in self.queued.items() if pfx == filename_prefix]

    async def wait(self, prompt_id: str) -> dict[str, Any]:
        if prompt_id in self.wait_errors:
            raise self.wait_errors[prompt_id]
        if self.wait_error is not None:
            raise self.wait_error
        if self.wait_raises and prompt_id not in self.queued:  # unknown to this server
            raise RuntimeError("history lost after pod restart")
        return {
            "9": {"images": [{"filename": f"{prompt_id}.png", "subfolder": "mw", "type": "output"}]}
        }

    async def download(
        self, filename: str, subfolder: str = "", folder_type: str = "output"
    ) -> bytes:
        # Return a tiny valid PNG.
        import io

        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (120, 100, 90)).save(buf, format="PNG")
        return buf.getvalue()

    async def find_outputs(
        self, filename_prefix: str, *, client_id: str | None = None
    ) -> list[OutputRef]:
        return list(self.disk_outputs.get(filename_prefix, []))


def _h6_recipe() -> RenderRecipe:
    return with_dummy_reference(
        RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    )


async def test_run_recipe_two_stage_writes_atomic_files_and_deterministic_prefixes(
    tmp_path: Path,
) -> None:
    tpl = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    client = FakeComfyRunnerClient()
    run_id = str(uuid.uuid4())

    manifest = await run_recipe(
        _h6_recipe(),
        template=tpl,
        catalog=catalog,
        client=client,
        output_root=tmp_path,
        seed=920001,
        run_id=run_id,
    )

    assert manifest.status == "completed"
    assert len(client.submitted) == 2
    run_dir = tmp_path / "runs" / run_id
    assert (run_dir / "run.json").exists()
    assert (run_dir / "0_pose_lock.workflow.json").exists()
    assert (run_dir / "0_pose_lock.meta.json").exists()
    assert (run_dir / "0_pose_lock.png").exists()
    assert (run_dir / "1_krea_refine.png").exists()

    # Deterministic SaveImage prefixes (A7).
    assert client.submitted[0]["9"]["inputs"]["filename_prefix"].startswith(f"mw/{run_id}_0_1_")
    assert client.submitted[1]["9"]["inputs"]["filename_prefix"].startswith(f"mw/{run_id}_1_1_")
    # Stage 1 uploaded Stage 0's PNG as img2img input.
    assert any(p.name == "0_pose_lock.png" for p in client.uploads)


async def test_resume_skips_completed_stage_and_recovers_submitted_via_find_outputs(
    tmp_path: Path,
) -> None:
    tpl = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    run_id = str(uuid.uuid4())
    run_dir = tmp_path / "runs" / run_id
    seed_run_json(tmp_path, run_id, _h6_recipe())

    # Pre-seed Stage 0 as 'submitted' (simulating pod restart losing /history).
    prefix0 = f"mw/{run_id[:8]}_0_1"
    (run_dir / "0_pose_lock.stage.json").write_text(
        json.dumps(
            StageStateFile(
                stage_index=0,
                stage_name="pose_lock",
                state="submitted",
                prompt_id="lost_pid",
                filename_prefix=prefix0,
                updated_at="2026-12-14T10:00:00Z",
            ).model_dump(mode="json")
        ),
        encoding="utf-8",
    )

    # Case A: neither /history nor disk has output -> StageOutcomeUnknownError (never blind resubmit!).
    client_lost = FakeComfyRunnerClient()
    client_lost.wait_raises = True
    with pytest.raises(StageOutcomeUnknownError, match="refusing blind resubmit"):
        await run_recipe(
            _h6_recipe(),
            template=tpl,
            catalog=catalog,
            client=client_lost,
            output_root=tmp_path,
            seed=920001,
            run_id=run_id,
            resume=True,
        )
    assert client_lost.submitted == []

    # Case B: disk has output under prefix -> recovers Stage 0 without resubmitting, then runs Stage 1!
    client_found = FakeComfyRunnerClient()
    client_found.wait_raises = True  # only affects Stage 0 wait; reset for Stage 1 below
    client_found.disk_outputs[prefix0] = [
        OutputRef(filename=f"{run_id[:8]}_0_1_00001_.png", subfolder="mw")
    ]

    orig_submit = client_found.submit

    async def _submit_stage1(wf: dict[str, Any], *, client_id: str | None = None) -> str:
        client_found.wait_raises = False
        return await orig_submit(wf, client_id=client_id)

    client_found.submit = _submit_stage1  # type: ignore[method-assign]

    manifest = await run_recipe(
        _h6_recipe(),
        template=tpl,
        catalog=catalog,
        client=client_found,
        output_root=tmp_path,
        seed=920001,
        run_id=run_id,
        resume=True,
    )
    assert manifest.status == "completed"
    # Stage 0 was NOT resubmitted; only Stage 1 was submitted!
    assert len(client_found.submitted) == 1
    assert client_found.submitted[0]["9"]["inputs"]["filename_prefix"].startswith(
        f"mw/{run_id}_1_1_"
    )


async def test_stage0_identity_short_circuit_and_pose_screen_blocking(tmp_path: Path) -> None:
    tpl = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    catalog = load_lora_catalog(DEFAULT_LORA_CATALOG_PATH)
    thresholds, thr_sha = load_thresholds(DEFAULT_THRESHOLDS_PATH)

    # Blocking pose screen (wrong aspect ratio) refuses run before touching client.
    bad_skel = SkeletonSpec(id="bad", canvas=(1024, 1024), keypoints={0: (0.5, 0.5)})
    with pytest.raises(PoseScreenBlockedError, match="aspect_match"):
        await run_recipe(
            _h6_recipe(),
            template=tpl,
            catalog=catalog,
            client=FakeComfyRunnerClient(),
            output_root=tmp_path,
            seed=1,
            skeleton=bad_skel,
        )

    # Calibrated DIFFERENT identity on Stage 0 short-circuits before Stage 1 (C3, ID-06).
    async def _qa_diff(img_path: Path, stage_idx: int) -> QAReport:
        return build_qa_report(
            image_path=img_path,
            wardrobe_mode="nude_draped",
            thresholds=thresholds,
            thresholds_hash=thr_sha,
            metrics={
                "identity": MetricResult(
                    name="identity",
                    verdict="fail",
                    value=0.05,
                    calibrated=True,
                    gating=True,
                    details={
                        "classification": "DIFFERENT",
                        "face_count": 1,
                        "face_px": 120.0,
                        "min_face_px": 80.0,
                        "thresholds_reference_sha256": "ref_ok",
                    },
                ),
                "skin_hf": MetricResult(name="skin_hf", verdict="pass", value=50.0),
                "clothing_leak": MetricResult(name="clothing_leak", verdict="skip"),
                "pose_adherence": MetricResult(name="pose_adherence", verdict="pass", value=0.1),
            },
        )

    client_sc = FakeComfyRunnerClient()
    manifest = await run_recipe(
        _h6_recipe(),
        template=tpl,
        catalog=catalog,
        client=client_sc,
        output_root=tmp_path,
        seed=1,
        current_reference_sha256="ref_ok",
        qa_hook=_qa_diff,
    )
    assert manifest.short_circuited is True
    assert len(client_sc.submitted) == 1  # Stage 1 skipped!

    # --continue-on-identity-fail overrides short-circuit.
    client_cont = FakeComfyRunnerClient()
    manifest2 = await run_recipe(
        _h6_recipe(),
        template=tpl,
        catalog=catalog,
        client=client_cont,
        output_root=tmp_path,
        seed=1,
        current_reference_sha256="ref_ok",
        continue_on_identity_fail=True,
        qa_hook=_qa_diff,
    )
    assert manifest2.short_circuited is False
    assert len(client_cont.submitted) == 2


def test_render_cli_dry_run_validates_shipped_h6_recipe() -> None:
    assert render_cli.main(["--recipe", str(H6_RECIPE_PATH), "--dry-run"]) == 0
