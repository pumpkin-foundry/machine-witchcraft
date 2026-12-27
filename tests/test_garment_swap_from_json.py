"""Tests for garment_swap_from_json.py -- FASHN-VTON graph construction and
config path resolution.

Covers:
- build_garment_swap_workflow() produces the exact 5-node spike-verified
  shape (LoadImage x2 -> FashnVtonLoader -> FashnVtonInference -> SaveImage).
- main()'s config-relative path resolution for person_image/garment_image.
- Missing config file raises SystemExit(1).
- Sidecar JSON provenance is written with the resolved job + prompt_id.

No real network/ComfyUI calls are made -- ComfyUIClient is mocked the same
way tests/test_image.py mocks it (MagicMock with AsyncMock methods
recording the submitted workflow).
"""

import json
import random
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import garment_swap_from_json
from agent.models import GarmentSwapJobSpec


def _make_spec(**overrides: Any) -> GarmentSwapJobSpec:
    defaults: dict[str, Any] = {
        "person_image": Path("/abs/person.png"),
        "garment_image": Path("/abs/garment.png"),
        "category": "tops",
        "garment_photo_type": "model",
    }
    defaults.update(overrides)
    return GarmentSwapJobSpec.model_validate(defaults)


def _make_mock_client() -> MagicMock:
    """Build a mock ComfyUIClient recording upload/submit calls, mirroring
    tests/test_image.py's _make_mock_client() pattern."""
    client = MagicMock()
    client.upload_image = AsyncMock(
        side_effect=lambda path, subfolder="mw_poses": f"mw_poses/mw_{path.name}"
    )
    client.submit = AsyncMock(return_value="prompt-id-123")
    client.wait = AsyncMock(
        return_value={"5": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}
    )
    client.download = AsyncMock(return_value=b"fake-png-bytes")
    client.aclose = AsyncMock()
    return client


def test_build_garment_swap_workflow_produces_expected_node_shape() -> None:
    spec = _make_spec(category="bottoms", garment_photo_type="flat-lay", steps=25, cfg=2.0)

    wf = garment_swap_from_json.build_garment_swap_workflow(
        "mw_poses/mw_person.png", "mw_poses/mw_garment.png", spec, seed=999
    )

    assert wf["1"] == {"class_type": "LoadImage", "inputs": {"image": "mw_poses/mw_person.png"}}
    assert wf["2"] == {"class_type": "LoadImage", "inputs": {"image": "mw_poses/mw_garment.png"}}

    assert wf["3"]["class_type"] == "FashnVtonLoader"
    assert wf["3"]["inputs"]["model"] == "fashn-ai/fashn-vton-1.5"

    inference = wf["4"]
    assert inference["class_type"] == "FashnVtonInference"
    assert inference["inputs"]["pipeline"] == ["3", 0]
    assert inference["inputs"]["person_image"] == ["1", 0]
    assert inference["inputs"]["garment_image"] == ["2", 0]
    assert inference["inputs"]["garment_photo_type"] == "flat-lay"
    assert inference["inputs"]["category"] == "bottoms"
    assert inference["inputs"]["skip_cfg_last_n_steps"] == 1
    assert inference["inputs"]["segmentation_free"] is True
    assert inference["inputs"]["steps"] == 25
    assert inference["inputs"]["cfg"] == 2.0
    assert inference["inputs"]["seed"] == 999
    assert inference["inputs"]["keep_model_loaded"] is True
    assert inference["inputs"]["pose_source"] == "auto"
    assert inference["inputs"]["parser_backend"] == "fashn_human_parser"

    assert wf["5"] == {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": "garment_swap", "images": ["4", 0]},
    }


def test_build_garment_swap_workflow_does_not_double_prefix_subfolder() -> None:
    """upload_image() already returns a subfolder-prefixed reference string
    -- build_garment_swap_workflow() must pass it through verbatim, not
    prepend the subfolder a second time (a real bug hit during this
    session's spike testing)."""
    spec = _make_spec()

    wf = garment_swap_from_json.build_garment_swap_workflow(
        "mw_poses/mw_abcdef123456.png", "mw_poses/mw_fedcba654321.png", spec, seed=1
    )

    assert wf["1"]["inputs"]["image"] == "mw_poses/mw_abcdef123456.png"
    assert wf["2"]["inputs"]["image"] == "mw_poses/mw_fedcba654321.png"
    assert "mw_poses/mw_poses/" not in json.dumps(wf)


@pytest.mark.asyncio
async def test_main_missing_config_raises_systemexit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setattr("sys.argv", ["garment_swap_from_json.py", "--config", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        await garment_swap_from_json.main()

    assert exc_info.value.code == 1


@pytest.mark.asyncio
async def test_main_resolves_image_paths_relative_to_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """person_image/garment_image in the job config are relative to the
    config file's OWN parent directory, not CWD -- mirrors
    controlnet.image_path's resolution convention in generate_from_json.py."""
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    (config_dir / "person.png").write_bytes(b"fake-person-png")
    (config_dir / "garment.png").write_bytes(b"fake-garment-png")

    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "person_image": "person.png",
                "garment_image": "garment.png",
                "category": "tops",
                "garment_photo_type": "model",
                "seed": 7,
                "output_dir": str(tmp_path / "output"),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(garment_swap_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr("sys.argv", ["garment_swap_from_json.py", "--config", str(config_path)])

    await garment_swap_from_json.main()

    uploaded_paths = [call.args[0] for call in client.upload_image.await_args_list]
    assert uploaded_paths == [
        (config_dir / "person.png").resolve(),
        (config_dir / "garment.png").resolve(),
    ]


@pytest.mark.asyncio
async def test_main_writes_provenance_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    (config_dir / "person.png").write_bytes(b"fake-person-png")
    (config_dir / "garment.png").write_bytes(b"fake-garment-png")

    out_dir = tmp_path / "output"
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "person_image": "person.png",
                "garment_image": "garment.png",
                "category": "one-pieces",
                "garment_photo_type": "flat-lay",
                "steps": 35,
                "cfg": 2.5,
                "seed": 123,
                "output_dir": str(out_dir),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(garment_swap_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr("sys.argv", ["garment_swap_from_json.py", "--config", str(config_path)])

    await garment_swap_from_json.main()

    png_files = list(out_dir.glob("*.png"))
    json_files = list(out_dir.glob("*.json"))
    assert len(png_files) == 1
    assert len(json_files) == 1
    assert png_files[0].read_bytes() == b"fake-png-bytes"

    sidecar = json.loads(json_files[0].read_text())
    assert sidecar["category"] == "one-pieces"
    assert sidecar["garment_photo_type"] == "flat-lay"
    assert sidecar["steps"] == 35
    assert sidecar["cfg"] == 2.5
    assert sidecar["seed"] == 123
    assert sidecar["prompt_id"] == "prompt-id-123"
    assert sidecar["person_image"] == str((config_dir / "person.png").resolve())
    assert sidecar["garment_image"] == str((config_dir / "garment.png").resolve())


@pytest.mark.asyncio
async def test_main_random_seed_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """seed omitted from the job config picks a random seed, mirroring
    generate_from_json.py's existing missing-seed handling."""
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    (config_dir / "person.png").write_bytes(b"fake-person-png")
    (config_dir / "garment.png").write_bytes(b"fake-garment-png")

    out_dir = tmp_path / "output"
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "person_image": "person.png",
                "garment_image": "garment.png",
                "category": "tops",
                "garment_photo_type": "model",
                "output_dir": str(out_dir),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(garment_swap_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr("sys.argv", ["garment_swap_from_json.py", "--config", str(config_path)])
    monkeypatch.setattr(random, "randint", lambda a, b: 4242)

    await garment_swap_from_json.main()

    json_files = list(out_dir.glob("*.json"))
    sidecar = json.loads(json_files[0].read_text())
    assert sidecar["seed"] == 4242
