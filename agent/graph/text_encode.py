"""Split CLIP-L / T5-XXL text encoding for Flux (Inc 7c, spec 4.3, GR-29)."""

from __future__ import annotations

from typing import Any

from agent.graph.core import _require_node


def apply_split_text_encode(
    wf: dict[str, Any],
    *,
    t5xxl: str,
    clip_l: str,
    guidance: float = 3.5,
) -> str:
    """Swap node ``"6"`` in place from ``CLIPTextEncode`` to ``CLIPTextEncodeFlux``.

    Preserves node ``"6"``'s existing ``clip`` link (so ``apply_loras()`` works
    before or after) and leaves all detail-region text encoders untouched.
    ``patch_scalars()`` detects ``CLIPTextEncodeFlux`` on node ``"6"`` and skips
    writing ``"text"`` so the split fields stay intact (GR-29).
    """
    _require_node(wf, "6")
    clip_ref = list(wf["6"]["inputs"]["clip"])
    wf["6"] = {
        "class_type": "CLIPTextEncodeFlux",
        "inputs": {
            "clip": clip_ref,
            "clip_l": clip_l,
            "t5xxl": t5xxl,
            "guidance": guidance,
        },
    }
    return "6"
