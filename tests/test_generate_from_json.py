"""Integration test for generate_from_json.py with a mocked ComfyUIClient.

Guards the identity path: a job JSON WITHOUT ``face_loras`` must leave the
FaceDetailer nodes reading the body-path model (which carries the identity
LoRA), not the bare UNet.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import generate_from_json

_TEMPLATE: dict[str, Any] = {
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["10", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["44", 0]}},
    "10": {"class_type": "VAELoader", "inputs": {}},
    "11": {"class_type": "DualCLIPLoader", "inputs": {}},
    "12": {"class_type": "UNETLoader", "inputs": {}},
    "13": {"class_type": "SamplerCustomAdvanced", "inputs": {"latent_image": ["27", 0]}},
    "17": {"class_type": "BasicScheduler", "inputs": {"steps": 20}},
    "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
    "26": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5}},
    "27": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
    "30": {"class_type": "ModelSamplingFlux", "inputs": {"model": ["12", 0]}},
    "40": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["11", 0]}},
    "43": {
        "class_type": "FaceDetailer",
        "inputs": {
            "model": ["30", 0],
            "clip": ["11", 0],
            "positive": ["26", 0],
            "negative": ["40", 0],
            "denoise": 0.4,
        },
    },
    "44": {
        "class_type": "FaceDetailer",
        "inputs": {
            "model": ["30", 0],
            "clip": ["11", 0],
            "positive": ["26", 0],
            "negative": ["40", 0],
            "denoise": 0.4,
        },
    },
}


def _model_ancestry(wf: dict[str, Any], node_id: str) -> list[dict[str, Any]]:
    """Follow ``inputs["model"]`` links upstream from node_id; return the nodes visited."""
    chain: list[dict[str, Any]] = []
    current = wf[node_id]["inputs"].get("model")
    while current is not None:
        node = wf[current[0]]
        chain.append(node)
        current = node["inputs"].get("model")
    return chain


async def _run_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: dict[str, Any]
) -> dict[str, Any]:
    template_path = tmp_path / "template.json"
    template_path.write_text(json.dumps(_TEMPLATE))
    config_path = tmp_path / "job.json"
    config = {"character_id": "persona_1", "prompt": "x", "output_dir": str(tmp_path / "o")}
    config_path.write_text(json.dumps({**config, **job}))
    submitted: list[dict[str, Any]] = []
    client = MagicMock()

    async def capture(workflow: dict[str, Any]) -> str:
        submitted.append(workflow)
        return "pid"

    client.submit = AsyncMock(side_effect=capture)
    client.wait = AsyncMock(
        return_value={"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}
    )
    client.download = AsyncMock(return_value=b"png")
    client.aclose = AsyncMock()
    monkeypatch.setattr(generate_from_json, "ComfyUIClient", lambda: client)
    monkeypatch.setattr(
        "sys.argv",
        ["generate_from_json.py", "--config", str(config_path), "--workflow", str(template_path)],
    )
    await generate_from_json.main()
    return submitted[0]


async def test_main_without_face_loras_facedetailer_inherits_body_identity_lora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wf = await _run_main(tmp_path, monkeypatch, {})

    assert "199" not in wf
    for d_id in ("43", "44"):
        ancestry = _model_ancestry(wf, d_id)
        lora_names = [n["inputs"]["lora_name"] for n in ancestry if n["class_type"] == "LoraLoader"]
        assert "saree_lora.safetensors" in lora_names, f"node {d_id} lost the identity LoRA"
        assert wf[d_id]["inputs"]["clip"] == ["11", 0]


async def test_main_with_face_loras_facedetailer_uses_only_face_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = {"face_loras": [{"lora_name": "face_only.safetensors", "lora_strength": 0.8}]}

    wf = await _run_main(tmp_path, monkeypatch, job)

    lora_names = [
        n["inputs"]["lora_name"]
        for n in _model_ancestry(wf, "43")
        if n["class_type"] == "LoraLoader"
    ]
    assert lora_names == ["face_only.safetensors"]
