"""PuLID-Flux identity injection for ComfyUI Flux graphs (Inc 7c, spec 4.3, GR-06/GR-07).

Targets the ``balazik/ComfyUI-PuLID-Flux`` node signature:
  - ``PulidFluxModelLoader(pulid_file)``
  - ``PulidFluxInsightFaceLoader(provider)``
  - ``PulidFluxEvaClipLoader()``
  - ``ApplyPulidFlux(model, pulid_flux, eva_clip, face_analysis, image, weight, start_at, end_at)``
"""

from __future__ import annotations

from typing import Any, NamedTuple

from agent.graph.core import NodeAllocator, _patch, _require_node

APPLY_PULID_REQUIRED_INPUTS: frozenset[str] = frozenset(
    {"model", "pulid_flux", "eva_clip", "face_analysis", "image", "weight", "start_at", "end_at"}
)


class PulidNodes(NamedTuple):
    """Node ids created by ``apply_pulid()`` so loaders can be shared with face-path PuLID."""

    pulid_loader_id: str
    insightface_loader_id: str
    eva_clip_loader_id: str
    ref_image_node_id: str
    apply_node_id: str


def apply_pulid(
    wf: dict[str, Any],
    alloc: NodeAllocator,
    *,
    ref_image_name: str,
    weight: float = 0.9,
    start_at: float = 0.0,
    end_at: float = 1.0,
    model_file: str = "pulid_flux_v0.9.1.safetensors",
    insightface_provider: str = "CUDA",
) -> PulidNodes:
    """Inject PuLID-Flux on the main generation path (guider ``22`` only).

    Symmetric assertion (GR-06):
      - Asserts ``wf["22"]["inputs"]["model"] == ["30", 0]`` before mutation,
        else raises ``ValueError``.
      - Leaves ``wf["17"]["inputs"]["model"]`` untouched at ``["30", 0]``
        (BasicScheduler stays on 30, matching recorded hero5 graphs).
      - All injected nodes are allocated via ``alloc`` (ids ``>= 1000``).
    """
    if not ref_image_name:
        raise ValueError("apply_pulid() requires a non-empty ref_image_name")

    _require_node(wf, "17")
    _require_node(wf, "22")
    _require_node(wf, "30")

    guider_model = wf["22"]["inputs"].get("model")
    if guider_model != ["30", 0]:
        raise ValueError(
            f"apply_pulid() requires node '22' model pre-state to be ['30', 0], "
            f"got {guider_model!r}"
        )

    pulid_loader_id = alloc.add(wf, "PulidFluxModelLoader", {"pulid_file": model_file})
    insightface_loader_id = alloc.add(
        wf, "PulidFluxInsightFaceLoader", {"provider": insightface_provider}
    )
    eva_clip_loader_id = alloc.add(wf, "PulidFluxEvaClipLoader", {})
    ref_image_node_id = alloc.add(wf, "LoadImage", {"image": ref_image_name})

    apply_node_id = alloc.add(
        wf,
        "ApplyPulidFlux",
        {
            "model": ["30", 0],
            "pulid_flux": [pulid_loader_id, 0],
            "eva_clip": [eva_clip_loader_id, 0],
            "face_analysis": [insightface_loader_id, 0],
            "image": [ref_image_node_id, 0],
            "weight": weight,
            "start_at": start_at,
            "end_at": end_at,
        },
    )

    _patch(wf, "22", "model", [apply_node_id, 0])

    return PulidNodes(
        pulid_loader_id=pulid_loader_id,
        insightface_loader_id=insightface_loader_id,
        eva_clip_loader_id=eva_clip_loader_id,
        ref_image_node_id=ref_image_node_id,
        apply_node_id=apply_node_id,
    )


def apply_pulid_to_face_path(
    wf: dict[str, Any],
    alloc: NodeAllocator,
    pulid_nodes: PulidNodes,
    face_model_handle: list[Any],
    *,
    weight: float = 0.9,
    start_at: float = 0.0,
    end_at: float = 1.0,
) -> str:
    """Add a second ``ApplyPulidFlux`` on a face-detailer model path, sharing loaders (GR-07).

    Driven by ``FaceDetailerSpec.pulid`` (experiment E2 arm 3, default off).
    Returns the allocated ``ApplyPulidFlux`` node id (``>= 1000``).
    """
    return alloc.add(
        wf,
        "ApplyPulidFlux",
        {
            "model": list(face_model_handle),
            "pulid_flux": [pulid_nodes.pulid_loader_id, 0],
            "eva_clip": [pulid_nodes.eva_clip_loader_id, 0],
            "face_analysis": [pulid_nodes.insightface_loader_id, 0],
            "image": [pulid_nodes.ref_image_node_id, 0],
            "weight": weight,
            "start_at": start_at,
            "end_at": end_at,
        },
    )
