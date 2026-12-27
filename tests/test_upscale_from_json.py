"""Tests for upscale_from_json.py -- the Phase 4 hi-res upscale/finishing
pass CLI runner.

Covers:
- main()'s config-relative path resolution for base_image.
- Missing config file raises SystemExit(1).
- The base image's real pixel dimensions (read via Pillow) reach the
  apply_hires_upscale_pass() builder call.
- The submitted graph gets both apply_loras() and apply_hires_upscale_pass()
  applied (verified via the recorded ComfyUIClient.submit() call args).
- Sidecar JSON provenance is written with the resolved job + computed
  target dimensions + prompt_id.
- Random seed when omitted, mirroring tests/test_refine_skin_from_json.py's
  existing coverage shape.

No real network/ComfyUI calls are made -- ComfyUIClient is mocked the same
way tests/test_refine_skin_from_json.py mocks it.
"""

import json
import random
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

import upscale_from_json
from agent.workflow_graph import _hires_target

_MINIMAL_TEMPLATE = {
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["10", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["44", 0]}},
    "10": {"class_type": "VAELoader", "inputs": {}},
    "11": {"class_type": "DualCLIPLoader", "inputs": {}},
    "12": {"class_type": "UNETLoader", "inputs": {}},
    "13": {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["25", 0],
            "guider": ["22", 0],
            "sampler": ["16", 0],
            "sigmas": ["17", 0],
            "latent_image": ["27", 0],
        },
    },
    "16": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    "17": {"class_type": "BasicScheduler", "inputs": {"steps": 20, "denoise": 1.0}},
    "22": {"class_type": "BasicGuider", "inputs": {"model": ["30", 0], "conditioning": ["26", 0]}},
    "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
    "26": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5, "conditioning": ["6", 0]}},
    "27": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024}},
    "30": {"class_type": "ModelSamplingFlux", "inputs": {"model": ["12", 0]}},
    "40": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
    "43": {
        "class_type": "FaceDetailer",
        "inputs": {"positive": ["26", 0], "negative": ["40", 0], "denoise": 0.4},
    },
    "44": {
        "class_type": "FaceDetailer",
        "inputs": {"positive": ["26", 0], "negative": ["40", 0], "denoise": 0.4},
    },
}


def _write_template(tmp_path: Path) -> Path:
    path = tmp_path / "template.json"
    path.write_text(json.dumps(_MINIMAL_TEMPLATE))
    return path


def _write_base_image(path: Path, size: tuple[int, int] = (768, 1152)) -> None:
    Image.new("RGB", size).save(path)


def _make_mock_client() -> MagicMock:
    client = MagicMock()
    client.upload_image = AsyncMock(
        side_effect=lambda path, subfolder="mw_poses": f"mw_poses/mw_{path.name}"
    )
    client.submit = AsyncMock(return_value="prompt-id-123")
    client.wait = AsyncMock(
        return_value={"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}
    )
    client.download = AsyncMock(return_value=b"fake-png-bytes")
    client.aclose = AsyncMock()
    return client


@pytest.mark.asyncio
async def test_main_missing_config_raises_systemexit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setattr("sys.argv", ["upscale_from_json.py", "--config", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        await upscale_from_json.main()

    assert exc_info.value.code == 1


@pytest.mark.asyncio
async def test_main_resolves_base_image_relative_to_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    _write_base_image(config_dir / "refine_output.png")

    template_path = _write_template(tmp_path)
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "refine_output.png",
                "prompt": "crisp fabric weave, natural skin pores",
                "denoise": 0.25,
                "seed": 7,
                "output_dir": str(tmp_path / "output"),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(upscale_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "upscale_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )

    await upscale_from_json.main()

    uploaded_paths = [call.args[0] for call in client.upload_image.await_args_list]
    assert uploaded_paths == [(config_dir / "refine_output.png").resolve()]


@pytest.mark.asyncio
async def test_main_reads_real_pixel_dimensions_and_passes_to_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    _write_base_image(config_dir / "refine_output.png", size=(768, 1152))

    template_path = _write_template(tmp_path)
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "refine_output.png",
                "prompt": "crisp fabric weave",
                "denoise": 0.25,
                "scale": 1.5,
                "seed": 7,
                "loras": [{"lora_name": "skin_texture.safetensors", "lora_strength": 1.4}],
                "output_dir": str(tmp_path / "output"),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(upscale_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "upscale_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )

    await upscale_from_json.main()

    submitted_wf = client.submit.await_args.args[0]
    tw, th = _hires_target(768, 1152, 1.5)

    # LoRA chain injected.
    assert submitted_wf["100"]["class_type"] == "LoraLoader"
    assert submitted_wf["100"]["inputs"]["lora_name"] == "skin_texture.safetensors"
    # Hi-res pass injected and wired using the REAL base image dimensions
    # (768x1152), not any spec default.
    assert submitted_wf["500"]["class_type"] == "LoadImage"
    assert submitted_wf["500"]["inputs"]["image"] == "mw_poses/mw_refine_output.png"
    assert submitted_wf["501"]["inputs"]["width"] == tw
    assert submitted_wf["501"]["inputs"]["height"] == th
    assert submitted_wf["30"]["inputs"]["width"] == tw
    assert submitted_wf["30"]["inputs"]["height"] == th
    assert submitted_wf["9"]["inputs"]["images"] == ["509", 0]


@pytest.mark.asyncio
async def test_main_writes_provenance_sidecar_with_target_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    _write_base_image(config_dir / "refine_output.png", size=(768, 1152))

    template_path = _write_template(tmp_path)
    out_dir = tmp_path / "output"
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "refine_output.png",
                "prompt": "crisp fabric weave",
                "denoise": 0.22,
                "steps": 24,
                "cfg": 4.0,
                "scale": 1.5,
                "seed": 123,
                "feather": 24,
                "output_dir": str(out_dir),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(upscale_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "upscale_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )

    await upscale_from_json.main()

    png_files = list(out_dir.glob("*.png"))
    json_files = list(out_dir.glob("*.json"))
    assert len(png_files) == 1
    assert len(json_files) == 1
    assert png_files[0].read_bytes() == b"fake-png-bytes"

    tw, th = _hires_target(768, 1152, 1.5)
    sidecar = json.loads(json_files[0].read_text())
    assert sidecar["base_width"] == 768
    assert sidecar["base_height"] == 1152
    assert sidecar["target_width"] == tw
    assert sidecar["target_height"] == th
    assert sidecar["scale"] == 1.5
    assert sidecar["denoise"] == 0.22
    assert sidecar["steps"] == 24
    assert sidecar["cfg"] == 4.0
    assert sidecar["seed"] == 123
    assert sidecar["feather"] == 24
    assert sidecar["face_protect"] == "composite"
    assert sidecar["face_bbox_threshold"] == 0.6
    assert sidecar["face_bbox_dilation"] == 6
    assert sidecar["face_crop_factor"] == 3.0
    assert sidecar["face_drop_size"] == 10
    assert sidecar["prompt_id"] == "prompt-id-123"
    assert sidecar["base_image"] == str((config_dir / "refine_output.png").resolve())


@pytest.mark.asyncio
async def test_main_random_seed_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    _write_base_image(config_dir / "refine_output.png")

    template_path = _write_template(tmp_path)
    out_dir = tmp_path / "output"
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "refine_output.png",
                "prompt": "crisp fabric weave",
                "denoise": 0.25,
                "output_dir": str(out_dir),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(upscale_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "upscale_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )
    monkeypatch.setattr(random, "randint", lambda a, b: 4242)

    await upscale_from_json.main()

    json_files = list(out_dir.glob("*.json"))
    sidecar = json.loads(json_files[0].read_text())
    assert sidecar["seed"] == 4242
