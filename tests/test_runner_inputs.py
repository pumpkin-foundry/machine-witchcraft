"""H5 runner inputs: ControlNet pose image, PuLID reference, and real find_outputs."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

import render_cli
from agent.pod.models import OutputRef
from agent.qa import SkeletonSpec
from agent.recipe import DEFAULT_LORA_CATALOG_PATH, RenderRecipe, load_lora_catalog
from agent.runner import (
    REPO_ROOT,
    ControlNetImageMissingError,
    ReferenceImageMissingError,
    resolve_repo_path,
    run_recipe,
)
from tests.recipe_helpers import DUMMY_REFERENCE, with_dummy_reference
from tests.test_runner import H6_RECIPE_PATH, TEMPLATE_PATH, FakeComfyRunnerClient

POSE_NAME = "mw_poses/mw_0123456789abcdef.png"


def _recipe(
    *, image_name: str | None, image_path: str | None = None, reference: str | None = None
) -> RenderRecipe:
    base = with_dummy_reference(
        RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    )
    data = base.model_dump(mode="json")
    data["stages"][0]["controlnet"]["image_name"] = image_name
    data["stages"][0]["controlnet"]["image_path"] = image_path
    if reference is not None:
        data["stages"][0]["pulid"]["reference_image"] = reference
    return RenderRecipe.model_validate(data)


def _skeleton() -> SkeletonSpec:
    return SkeletonSpec(
        id="s",
        canvas=(768, 1152),
        keypoints={1: (0.5, 0.2), 2: (0.4, 0.2), 5: (0.6, 0.2), 8: (0.45, 0.55), 11: (0.55, 0.55)},
    )


async def _run(
    tmp_path: Path,
    recipe: RenderRecipe,
    client: FakeComfyRunnerClient,
    **kw: Any,
) -> Any:
    return await run_recipe(
        recipe,
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=client,
        output_root=tmp_path,
        seed=1,
        run_id=str(uuid.uuid4()),
        **kw,
    )


def _load_images(wf: dict[str, Any]) -> list[str]:
    return [str(n["inputs"]["image"]) for n in wf.values() if n.get("class_type") == "LoadImage"]


async def test_controlnet_image_name_that_is_a_local_file_is_uploaded_and_renamed(
    tmp_path: Path,
) -> None:
    pose = tmp_path / "pose_local.png"
    pose.write_bytes(DUMMY_REFERENCE.read_bytes())
    client = FakeComfyRunnerClient()
    await _run(tmp_path, _recipe(image_name=str(pose)), client)
    assert pose in client.uploads
    assert "pose_local.png" in _load_images(client.submitted[0])  # the fake returns path.name


async def test_controlnet_image_path_that_exists_is_uploaded(tmp_path: Path) -> None:
    pose = tmp_path / "skel.png"
    pose.write_bytes(DUMMY_REFERENCE.read_bytes())
    client = FakeComfyRunnerClient()
    await _run(tmp_path, _recipe(image_name=None, image_path=str(pose)), client)
    assert pose in client.uploads
    assert "skel.png" in _load_images(client.submitted[0])


async def test_controlnet_preuploaded_server_name_passes_through_unchanged(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    await _run(tmp_path, _recipe(image_name=POSE_NAME), client)
    assert POSE_NAME in _load_images(client.submitted[0])
    assert all(p.name != "mw_0123456789abcdef.png" for p in client.uploads)


async def test_controlnet_image_name_that_is_neither_local_nor_preuploaded_renders_skeleton(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    manifest = await _run(tmp_path, _recipe(image_name="pose_h6.png"), client, skeleton=_skeleton())
    pose_png = tmp_path / "runs" / manifest.run_id / "0_pose_lock.pose.png"
    assert pose_png.exists()
    assert pose_png in client.uploads
    assert "0_pose_lock.pose.png" in _load_images(client.submitted[0])


async def test_controlnet_image_name_neither_local_nor_preuploaded_without_skeleton_raises(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    with pytest.raises(ControlNetImageMissingError, match="pose_h6.png"):
        await _run(tmp_path, _recipe(image_name="pose_h6.png"), client)
    assert client.submitted == []


async def test_preuploaded_mw_poses_name_wins_over_a_skeleton_and_is_not_uploaded(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    manifest = await _run(tmp_path, _recipe(image_name=POSE_NAME), client, skeleton=_skeleton())
    assert POSE_NAME in _load_images(client.submitted[0])
    assert not (tmp_path / "runs" / manifest.run_id / "0_pose_lock.pose.png").exists()
    assert all("mw_0123" not in p.name for p in client.uploads)


async def test_local_image_name_file_wins_over_a_skeleton(tmp_path: Path) -> None:
    pose = tmp_path / "pose_local.png"
    pose.write_bytes(DUMMY_REFERENCE.read_bytes())
    client = FakeComfyRunnerClient()
    await _run(tmp_path, _recipe(image_name=str(pose)), client, skeleton=_skeleton())
    assert pose in client.uploads
    assert "pose_local.png" in _load_images(client.submitted[0])


async def test_missing_image_path_raises_even_when_a_skeleton_is_present(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    with pytest.raises(ControlNetImageMissingError, match="image_path"):
        await _run(
            tmp_path,
            _recipe(image_name=None, image_path=str(tmp_path / "absent_pose.png")),
            client,
            skeleton=_skeleton(),
        )
    assert client.submitted == []


async def test_missing_pulid_reference_raises_instead_of_silently_skipping(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    with pytest.raises(ReferenceImageMissingError, match="PuLID reference"):
        await _run(tmp_path, _recipe(image_name=POSE_NAME, reference="nope/missing.png"), client)
    assert client.submitted == []


async def test_relative_pulid_reference_resolves_against_repo_root_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # a cwd that does NOT contain tests/fixtures
    rel = "tests/fixtures/pulid_ref_dummy.png"
    client = FakeComfyRunnerClient()
    await _run(tmp_path, _recipe(image_name=POSE_NAME, reference=rel), client)
    assert REPO_ROOT / rel in client.uploads


def test_resolve_repo_path_is_cwd_independent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert resolve_repo_path(Path("a/b.png")) == REPO_ROOT / "a" / "b.png"
    assert resolve_repo_path(Path("/abs/x.png")) == Path("/abs/x.png")


def test_outputs_matching_prefix_matches_exact_attempt_only() -> None:
    history = {
        "p1": {
            "outputs": {
                "9": {
                    "images": [
                        {"filename": "ab_0_1_00001_.png", "subfolder": "mw", "type": "output"},
                        {"filename": "ab_0_10_00001_.png", "subfolder": "mw", "type": "output"},
                        {"filename": "ab_0_1x_00001_.png", "subfolder": "mw", "type": "output"},
                    ]
                }
            }
        },
        "p2": {"outputs": {}},
        "p3": "junk",
    }
    refs = render_cli.outputs_matching_prefix(history, "mw/ab_0_1")
    assert refs == [OutputRef(filename="ab_0_1_00001_.png", subfolder="mw", type="output")]


class _HistoryClient:
    def __init__(self, history: dict[str, Any], on_disk: set[str], fail_status: int = 404) -> None:
        self.history = history
        self.on_disk = on_disk
        self.fail_status = fail_status

    async def history_snapshot(self) -> dict[str, Any]:
        return self.history

    async def view_exists(self, filename: str, subfolder: str, type_: str = "output") -> bool:
        if f"{subfolder}/{filename}" in self.on_disk:
            return True
        if self.fail_status == 404:
            return False
        req = httpx.Request("GET", "http://c/view")
        raise httpx.HTTPStatusError(
            "boom", request=req, response=httpx.Response(self.fail_status, request=req)
        )


async def test_adapter_find_outputs_uses_history_first() -> None:
    hist = {
        "p": {"outputs": {"9": {"images": [{"filename": "ab_0_1_00001_.png", "subfolder": "mw"}]}}}
    }
    adapter = render_cli._LocalComfyAdapter(_HistoryClient(hist, set()))  # type: ignore[arg-type]
    refs = await adapter.find_outputs("mw/ab_0_1")
    assert [r.filename for r in refs] == ["ab_0_1_00001_.png"]


async def test_adapter_find_outputs_probes_view_when_history_is_lost_after_restart() -> None:
    client = _HistoryClient({}, {"mw/ab_0_1_00001_.png", "mw/ab_0_1_00002_.png"})
    adapter = render_cli._LocalComfyAdapter(client)  # type: ignore[arg-type]
    refs = await adapter.find_outputs("mw/ab_0_1")
    assert [r.filename for r in refs] == ["ab_0_1_00001_.png", "ab_0_1_00002_.png"]
    assert await adapter.find_outputs("mw/zz_0_1") == []


async def test_adapter_find_outputs_surfaces_non_404_errors() -> None:
    adapter = render_cli._LocalComfyAdapter(_HistoryClient({}, set(), fail_status=500))  # type: ignore[arg-type]
    with pytest.raises(httpx.HTTPStatusError):
        await adapter.find_outputs("mw/ab_0_1")


async def test_missing_image_path_without_skeleton_raises_before_submitting(
    tmp_path: Path,
) -> None:
    client = FakeComfyRunnerClient()
    with pytest.raises(ControlNetImageMissingError):
        await _run(
            tmp_path, _recipe(image_name=None, image_path=str(tmp_path / "absent.png")), client
        )
    assert client.submitted == []
