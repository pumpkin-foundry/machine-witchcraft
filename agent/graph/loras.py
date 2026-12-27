"""LoRA chain injection for ComfyUI Flux workflow graphs (legacy band 100-199)."""

from collections.abc import Sequence
from typing import Any

from agent.graph.core import NodeAllocator, reserve
from agent.models import LoraSpec


def _build_lora_chain_allocated(
    wf: dict[str, Any],
    alloc: NodeAllocator,
    loras: Sequence[LoraSpec],
    base_model_input: list[Any],
    base_clip_input: list[Any],
) -> str | None:
    seen_names: dict[str, int] = {}
    prev_id: str | None = None
    for i, lora in enumerate(loras):
        name = lora.comfy_name
        if name in seen_names:
            raise ValueError(
                f"duplicate LoRA {name!r} in stack (positions "
                f"{seen_names[name]} and {i}) -- applying the same LoRA "
                "twice is almost certainly a config mistake"
            )
        seen_names[name] = i

        model_input = base_model_input if prev_id is None else [prev_id, 0]
        clip_input = base_clip_input if prev_id is None else [prev_id, 1]

        prev_id = alloc.add(
            wf,
            "LoraLoader",
            {
                "lora_name": name,
                "strength_model": lora.lora_strength,
                "strength_clip": lora.lora_strength,
                "model": model_input,
                "clip": clip_input,
            },
        )

    return prev_id


def _build_lora_chain(
    wf: dict[str, Any],
    loras: Sequence[LoraSpec],
    start_id: int,
    base_model_input: list[Any],
    base_clip_input: list[Any],
) -> str | None:
    seen_names: dict[str, int] = {}
    for i, lora in enumerate(loras):
        name = lora.comfy_name
        if name in seen_names:
            raise ValueError(
                f"duplicate LoRA {name!r} in stack (positions "
                f"{seen_names[name]} and {i}) -- applying the same LoRA "
                "twice is almost certainly a config mistake"
            )
        seen_names[name] = i

        node_id = str(start_id + i)
        reserve(wf, node_id)

        model_input = base_model_input if i == 0 else [str(start_id + i - 1), 0]
        clip_input = base_clip_input if i == 0 else [str(start_id + i - 1), 1]

        wf[node_id] = {
            "inputs": {
                "lora_name": name,
                "strength_model": lora.lora_strength,
                "strength_clip": lora.lora_strength,
                "model": model_input,
                "clip": clip_input,
            },
            "class_type": "LoraLoader",
        }

    return str(start_id + len(loras) - 1) if loras else None


def apply_loras(
    wf: dict[str, Any],
    loras: Sequence[LoraSpec],
    face_loras: Sequence[LoraSpec] = (),
    *,
    alloc: NodeAllocator | None = None,
) -> str | None:
    """Chain LoraLoader nodes ahead of the base model/clip loaders.

    The ``loras`` sequence is applied to the main body/global generation path
    in the legacy ``100-149`` band.
    The ``face_loras`` sequence (and cloned ``ModelSamplingFlux``) is applied
    EXCLUSIVELY to the FaceDetailer (nodes 43/44) path via ``NodeAllocator``
    (ids ``>= 1000``), preventing heavy body anatomy LoRAs from bleeding onto
    the face. If no detailer node exists in ``wf``, no clone or face-LoRA
    chain is created.

    Args:
        wf: The workflow graph dict to mutate in place.
        loras: Ordered stack of LoRAs to chain for the body/global prompt.
        face_loras: Ordered stack of LoRAs to chain exclusively for the FaceDetailer.
        alloc: Optional shared ``NodeAllocator`` for new face-path nodes. If
            omitted, a fresh ``NodeAllocator(wf)`` is created when needed.

    Returns:
        The node id (as a string) of the last LoraLoader injected on the main path,
        so future phases can chain off it. ``None`` if ``loras`` was empty.
    """
    if not loras and not face_loras:
        return None

    import copy

    # 1. Decouple FaceDetailer from the main body path ONLY when face LoRAs
    # exist AND at least one detailer node is still present in wf. Without
    # face_loras the detailers stay on node "30" so they inherit the body-path
    # identity LoRA. Face-LoRA nodes and the ModelSamplingFlux clone are
    # allocated via NodeAllocator (ids >= 1000; Inc 7b, spec 4.2).
    detailer_ids = [
        nid
        for nid, node in wf.items()
        if nid in ("43", "44") or node.get("class_type") == "FaceDetailer"
    ]
    if face_loras and "30" in wf and detailer_ids:
        allocator = alloc if alloc is not None else NodeAllocator(wf)
        last_face_id = _build_lora_chain_allocated(
            wf, allocator, face_loras, base_model_input=["12", 0], base_clip_input=["11", 0]
        )
        assert last_face_id is not None  # face_loras is non-empty
        clone_inputs = copy.deepcopy(wf["30"]["inputs"])
        clone_inputs["model"] = [last_face_id, 0]
        face_sampling_id = allocator.add(
            wf, wf["30"].get("class_type", "ModelSamplingFlux"), clone_inputs
        )
        face_model_input = [face_sampling_id, 0]
        face_clip_input = [last_face_id, 1]

        for d_id in detailer_ids:
            wf[d_id]["inputs"]["model"] = face_model_input
            wf[d_id]["inputs"]["clip"] = face_clip_input

    # 2. Build the main body LoRA stack (legacy band 100-149)
    last_node_id = _build_lora_chain(
        wf, loras, start_id=100, base_model_input=["12", 0], base_clip_input=["11", 0]
    )

    if last_node_id:
        wf["30"]["inputs"]["model"] = [last_node_id, 0]
        wf["6"]["inputs"]["clip"] = [last_node_id, 1]

    return last_node_id
