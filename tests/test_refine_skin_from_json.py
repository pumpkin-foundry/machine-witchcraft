"""Tests for refine_skin_from_json.py -- the Pass 2 face-protected
skin/garment-texture refine pass CLI runner.

Covers:
- main()'s config-relative path resolution for base_image.
- Missing config file raises SystemExit(1).
- The submitted graph gets both apply_loras() and apply_skin_refine_pass()
  applied (verified via the recorded ComfyUIClient.submit() call args).
- Sidecar JSON provenance is written with the resolved job + prompt_id.
- Random seed when omitted, mirroring garment_swap_from_json.py's existing
  test coverage shape.

No real network/ComfyUI calls are made -- ComfyUIClient is mocked the same
way tests/test_garment_swap_from_json.py mocks it.
"""

import json
import random
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import refine_skin_from_json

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
    monkeypatch.setattr("sys.argv", ["refine_skin_from_json.py", "--config", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        await refine_skin_from_json.main()

    assert exc_info.value.code == 1


@pytest.mark.asyncio
async def test_main_resolves_base_image_relative_to_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    (config_dir / "pass1.png").write_bytes(b"fake-pass1-png")

    template_path = _write_template(tmp_path)
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "pass1.png",
                "prompt": "natural skin pores, visible fabric weave",
                "denoise": 0.3,
                "seed": 7,
                "output_dir": str(tmp_path / "output"),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(refine_skin_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "refine_skin_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )

    await refine_skin_from_json.main()

    uploaded_paths = [call.args[0] for call in client.upload_image.await_args_list]
    assert uploaded_paths == [(config_dir / "pass1.png").resolve()]


@pytest.mark.asyncio
async def test_main_submits_graph_with_loras_and_refine_pass_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    (config_dir / "pass1.png").write_bytes(b"fake-pass1-png")

    template_path = _write_template(tmp_path)
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "pass1.png",
                "prompt": "natural skin pores, visible fabric weave",
                "denoise": 0.3,
                "seed": 7,
                "loras": [{"lora_name": "skin_texture.safetensors", "lora_strength": 1.4}],
                "output_dir": str(tmp_path / "output"),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(refine_skin_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "refine_skin_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )

    await refine_skin_from_json.main()

    submitted_wf = client.submit.await_args.args[0]
    # LoRA chain injected.
    assert submitted_wf["100"]["class_type"] == "LoraLoader"
    assert submitted_wf["100"]["inputs"]["lora_name"] == "skin_texture.safetensors"
    assert submitted_wf["30"]["inputs"]["model"] == ["100", 0]
    # Skin-refine pass injected and wired.
    assert submitted_wf["400"]["class_type"] == "LoadImage"
    assert submitted_wf["400"]["inputs"]["image"] == "mw_poses/mw_pass1.png"
    assert submitted_wf["9"]["inputs"]["images"] == ["408", 0]
    assert submitted_wf["13"]["inputs"]["latent_image"] == ["406", 0]
    assert submitted_wf["6"]["inputs"]["text"] == "natural skin pores, visible fabric weave"
    assert submitted_wf["17"]["inputs"]["denoise"] == 0.3


@pytest.mark.asyncio
async def test_main_writes_provenance_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    (config_dir / "pass1.png").write_bytes(b"fake-pass1-png")

    template_path = _write_template(tmp_path)
    out_dir = tmp_path / "output"
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "pass1.png",
                "prompt": "natural skin pores",
                "denoise": 0.28,
                "steps": 24,
                "cfg": 4.0,
                "seed": 123,
                "feather": 24,
                "output_dir": str(out_dir),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(refine_skin_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "refine_skin_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )

    await refine_skin_from_json.main()

    png_files = list(out_dir.glob("*.png"))
    json_files = list(out_dir.glob("*.json"))
    assert len(png_files) == 1
    assert len(json_files) == 1
    assert png_files[0].read_bytes() == b"fake-png-bytes"

    sidecar = json.loads(json_files[0].read_text())
    assert sidecar["denoise"] == 0.28
    assert sidecar["steps"] == 24
    assert sidecar["cfg"] == 4.0
    assert sidecar["seed"] == 123
    assert sidecar["feather"] == 24
    assert sidecar["prompt_id"] == "prompt-id-123"
    assert sidecar["base_image"] == str((config_dir / "pass1.png").resolve())


@pytest.mark.asyncio
async def test_main_random_seed_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "jobs"
    config_dir.mkdir()
    (config_dir / "pass1.png").write_bytes(b"fake-pass1-png")

    template_path = _write_template(tmp_path)
    out_dir = tmp_path / "output"
    config_path = config_dir / "job.json"
    config_path.write_text(
        json.dumps(
            {
                "base_image": "pass1.png",
                "prompt": "natural skin pores",
                "denoise": 0.3,
                "output_dir": str(out_dir),
            }
        )
    )

    client = _make_mock_client()
    monkeypatch.setattr(refine_skin_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "refine_skin_from_json.py",
            "--config",
            str(config_path),
            "--workflow",
            str(template_path),
        ],
    )
    monkeypatch.setattr(random, "randint", lambda a, b: 4242)

    await refine_skin_from_json.main()

    json_files = list(out_dir.glob("*.json"))
    sidecar = json.loads(json_files[0].read_text())
    assert sidecar["seed"] == 4242
