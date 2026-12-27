"""Staged base-image injection for ComfyUI Flux workflow graphs (legacy band 220-229)."""

from typing import Any

from agent.graph.core import _patch, reserve


def apply_base_image(wf: dict[str, Any], image_name: str) -> str | None:
    """Inject a staged-flow base image ahead of apply_detail_regions().

    Pure graph mutation, no I/O -- follows the apply_controlnet() pattern
    exactly. See docs/superpowers/specs/
    2026-09-16-flux-pose-derived-detail-regions.md section 6.2 for the
    full design rationale (why the base chain needs an explicit seam at
    all: across two separate ComfyUI submissions there is no node
    reference that can express "the output of a previous job", only a
    file on disk).

    ORDERING CONTRACT, AND IT IS STRICT: this function MUST be called
    BEFORE apply_detail_regions(). See the "220-229" section of this
    module's docstring for the full failure mode if this is violated.

    Args:
        wf: The workflow graph dict to mutate in place.
        image_name: Already-uploaded server-side filename for the
            LoadImage node (e.g. from ``ComfyUIClient.upload_image()``).
            Empty or falsy is a no-op returning ``None`` -- byte-identical
            output, the regression-test branch mirroring
            ``apply_controlnet(wf, None)``.

    Returns:
        The node id of the injected LoadImage ("220"), or ``None`` when
        ``image_name`` is empty/falsy.

    Raises:
        ValueError: If node "220" already exists in ``wf`` (via reserve()).
        KeyError: If template-owned prerequisite node "9" is missing from ``wf``.
    """
    if not image_name:
        return None

    reserve(wf, "220")
    wf["220"] = {
        "inputs": {"image": image_name},
        "class_type": "LoadImage",
    }

    _patch(wf, "9", "images", ["220", 0])

    return "220"
