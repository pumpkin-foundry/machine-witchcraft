"""M3-D: only real, small, in-bounds images may be uploaded to the pod."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent.recipe import DEFAULT_LORA_CATALOG_PATH, RenderRecipe, load_lora_catalog
from agent.runner import REPO_ROOT, UploadRejectedError, run_recipe, validate_upload_path
from tests.recipe_helpers import DUMMY_REFERENCE, with_dummy_reference
from tests.test_runner import H6_RECIPE_PATH, TEMPLATE_PATH, FakeComfyRunnerClient


@pytest.fixture
def outside_dir() -> Any:
    """A directory that is neither in the repo nor on the (pytest-tmp) allowlist."""
    with tempfile.TemporaryDirectory(prefix="mw-outside-") as d:
        yield Path(d)


def test_fixture_png_inside_repo_is_accepted() -> None:
    assert validate_upload_path(DUMMY_REFERENCE) == DUMMY_REFERENCE.resolve()


def test_allowlisted_tmp_png_is_accepted(tmp_path: Path) -> None:
    p = tmp_path / "ok.png"
    p.write_bytes(DUMMY_REFERENCE.read_bytes())
    assert validate_upload_path(p) == p.resolve()


def test_absolute_path_to_a_fake_key_file_is_rejected(outside_dir: Path) -> None:
    key = outside_dir / "id_ed25519"
    key.write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nfake\n", encoding="utf-8")
    with pytest.raises(UploadRejectedError, match="suffix"):
        validate_upload_path(key)


def test_png_outside_repo_and_allowlist_is_rejected(outside_dir: Path) -> None:
    p = outside_dir / "x.png"
    p.write_bytes(DUMMY_REFERENCE.read_bytes())
    with pytest.raises(UploadRejectedError, match="outside"):
        validate_upload_path(p)


def test_env_allowlist_admits_an_extra_directory(
    outside_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = outside_dir / "x.png"
    p.write_bytes(DUMMY_REFERENCE.read_bytes())
    monkeypatch.setenv("MW_UPLOAD_ALLOWLIST", str(outside_dir))
    assert validate_upload_path(p) == p.resolve()


def test_dotdot_relative_path_escaping_the_repo_is_rejected() -> None:
    with pytest.raises(UploadRejectedError):
        validate_upload_path(REPO_ROOT / ".." / "x" / "fake_secret")


def test_txt_renamed_png_with_bad_magic_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "notes.png"
    p.write_text("this is not an image", encoding="utf-8")
    with pytest.raises(UploadRejectedError, match="not a valid image"):
        validate_upload_path(p)


def test_oversized_file_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "big.png"
    p.write_bytes(DUMMY_REFERENCE.read_bytes())
    monkeypatch.setattr("agent.runner.MAX_UPLOAD_BYTES", 10)
    with pytest.raises(UploadRejectedError, match="too large"):
        validate_upload_path(p)


def test_symlink_is_resolved_before_the_bounds_check(tmp_path: Path, outside_dir: Path) -> None:
    target = outside_dir / "real.png"
    target.write_bytes(DUMMY_REFERENCE.read_bytes())
    link = tmp_path / "innocent.png"  # inside the allowlist, but points outside it
    os.symlink(target, link)
    with pytest.raises(UploadRejectedError, match="outside"):
        validate_upload_path(link)


def _run(tmp_path: Path, **kw: Any) -> Any:
    recipe = with_dummy_reference(
        RenderRecipe.model_validate_json(H6_RECIPE_PATH.read_text(encoding="utf-8"))
    )
    data = recipe.model_dump(mode="json")
    for key, value in kw.items():
        data["stages"][0]["pulid" if key == "reference" else "controlnet"][
            "reference_image" if key == "reference" else key
        ] = value
    return run_recipe(
        RenderRecipe.model_validate(data),
        template=json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")),
        catalog=load_lora_catalog(DEFAULT_LORA_CATALOG_PATH),
        client=FakeComfyRunnerClient(),
        output_root=tmp_path,
        seed=1,
    )


async def test_runner_refuses_a_pulid_reference_that_is_not_an_image(tmp_path: Path) -> None:
    fake = tmp_path / "ref.png"
    fake.write_text("ssh-key-ish text", encoding="utf-8")
    with pytest.raises(UploadRejectedError):
        await _run(tmp_path, reference=str(fake))


async def test_runner_refuses_a_controlnet_image_name_pointing_at_a_secret_file(
    tmp_path: Path, outside_dir: Path
) -> None:
    secret = outside_dir / "fake_secret"
    secret.write_text("hunter2", encoding="utf-8")
    with pytest.raises(UploadRejectedError):
        await _run(tmp_path, image_name=str(secret))


async def test_runner_refuses_traversal_in_a_preuploaded_pose_name(tmp_path: Path) -> None:
    with pytest.raises(UploadRejectedError, match="pre-uploaded"):
        await _run(tmp_path, image_name="mw_poses/../../etc/passwd")
