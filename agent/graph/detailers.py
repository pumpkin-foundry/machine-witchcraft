"""Face/hand FaceDetailer discovery, patching, and pruning (Inc 7c, spec 4.3, GR-01/GR-02).

Identifies detailer nodes by their ``bbox_detector`` provider's ``model_name``
(``face_yolov8m`` vs ``hand_yolov8s``) rather than literal node ids ``"43"``/
``"44"`` or ``class_type`` alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_FACE_DETECTOR_SUBSTR = "face_yolov8m"
_HAND_DETECTOR_SUBSTR = "hand_yolov8s"


def _detector_model_name(wf: dict[str, Any], detailer_node: dict[str, Any]) -> str:
    ref = detailer_node.get("inputs", {}).get("bbox_detector")
    if isinstance(ref, list) and len(ref) == 2 and isinstance(ref[0], str) and ref[0] in wf:
        provider = wf[ref[0]]
        model_name = provider.get("inputs", {}).get("model_name", "")
        if isinstance(model_name, str):
            return model_name
    return ""


def find_detailer_nodes(wf: dict[str, Any]) -> dict[str, str | None]:
    """Locate face and hand ``FaceDetailer`` nodes by their detector model name."""
    found: dict[str, str | None] = {"face": None, "hands": None}
    for node_id, node in wf.items():
        if node.get("class_type") != "FaceDetailer":
            continue
        model_name = _detector_model_name(wf, node).lower()
        if _FACE_DETECTOR_SUBSTR in model_name:
            found["face"] = node_id
        elif _HAND_DETECTOR_SUBSTR in model_name:
            found["hands"] = node_id
    return found


def _is_referenced(wf: dict[str, Any], target_id: str) -> bool:
    for node in wf.values():
        for val in node.get("inputs", {}).values():
            if isinstance(val, list) and len(val) == 2 and val[0] == target_id:
                return True
    return False


def _prune_detailer(wf: dict[str, Any], node_id: str) -> None:
    """Remove ``node_id`` and splice its ``image`` input into every downstream consumer."""
    node = wf.pop(node_id)
    upstream_image = node.get("inputs", {}).get("image")
    detector_ref = node.get("inputs", {}).get("bbox_detector")

    if upstream_image is not None:
        for other in wf.values():
            inputs = other.get("inputs", {})
            for key, val in list(inputs.items()):
                if isinstance(val, list) and len(val) == 2 and val[0] == node_id and val[1] == 0:
                    inputs[key] = list(upstream_image)

    # Also prune the UltralyticsDetectorProvider if nothing else references it.
    if (
        isinstance(detector_ref, list)
        and len(detector_ref) == 2
        and isinstance(detector_ref[0], str)
        and detector_ref[0] in wf
        and not _is_referenced(wf, detector_ref[0])
    ):
        wf.pop(detector_ref[0])


def configure_detailers(
    wf: dict[str, Any],
    *,
    face: Mapping[str, Any] | None = None,
    hands: Mapping[str, Any] | None = None,
) -> dict[str, str | None]:
    """Configure or prune face and hand ``FaceDetailer`` nodes identified by detector model.

    Args:
        wf: Workflow graph dict mutated in place.
        face: Mapping of input overrides (e.g. ``{"denoise": 0.22, "steps": 20, "scheduler": "beta"}``)
            to keep & patch the face detailer, or ``None`` to prune it and splice
            its upstream image straight to downstream consumers.
        hands: Same for the hand detailer (``hand_yolov8s``).

    Returns:
        Dict ``{"face": node_id | None, "hands": node_id | None}`` of remaining detailers.
    """
    found = find_detailer_nodes(wf)
    remaining: dict[str, str | None] = {"face": None, "hands": None}

    for kind, cfg in (("face", face), ("hands", hands)):
        node_id = found[kind]
        if node_id is None:
            continue
        if cfg is None:
            _prune_detailer(wf, node_id)
        else:
            for key, value in cfg.items():
                wf[node_id]["inputs"][key] = value
            remaining[kind] = node_id

    return remaining
