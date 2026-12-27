"""Img2img input injection and UNet checkpoint switching (Inc 7c, spec 4.3, GR-28)."""

from __future__ import annotations

import math
from typing import Any

from agent.graph.core import NodeAllocator, _patch, _require_node


def apply_img2img_input(
    wf: dict[str, Any],
    alloc: NodeAllocator,
    *,
    image_name: str,
    denoise: float,
) -> tuple[str, str]:
    """Inject a LoadImage + VAEEncode img2img input and wire it to sampler ``13`` / scheduler ``17``.

    Guards (GR-28): ``denoise`` must be strictly in ``(0.0, 1.0)`` and finite;
    values ``<= 0``, ``>= 1.0``, ``NaN``, or ``Inf`` raise ``ValueError``.
    All injected nodes are allocated via ``alloc`` (ids ``>= 1000``).

    Returns:
        ``(load_image_id, vae_encode_id)``.
    """
    if not image_name:
        raise ValueError("apply_img2img_input() requires a non-empty image_name")
    if math.isnan(denoise) or math.isinf(denoise) or denoise <= 0.0 or denoise >= 1.0:
        raise ValueError(
            f"apply_img2img_input() requires finite denoise in (0.0, 1.0), got {denoise!r}"
        )

    _require_node(wf, "10")
    _require_node(wf, "13")
    _require_node(wf, "17")

    load_id = alloc.add(wf, "LoadImage", {"image": image_name})
    encode_id = alloc.add(wf, "VAEEncode", {"pixels": [load_id, 0], "vae": ["10", 0]})

    _patch(wf, "13", "latent_image", [encode_id, 0])
    _patch(wf, "17", "denoise", denoise)

    return load_id, encode_id


def set_unet(
    wf: dict[str, Any],
    unet_name: str,
    *,
    weight_dtype: str | None = None,
) -> None:
    """Switch the template's UNETLoader (node ``12``) checkpoint (e.g. dev -> Krea)."""
    if not unet_name:
        raise ValueError("set_unet() requires a non-empty unet_name")
    _require_node(wf, "12")
    _patch(wf, "12", "unet_name", unet_name)
    if weight_dtype is not None:
        _patch(wf, "12", "weight_dtype", weight_dtype)
