"""ControlNet conditioning injection for ComfyUI Flux workflow graphs (legacy band 200-219)."""

from typing import Any

from agent.graph.core import _patch, _require_node, reserve
from agent.models import ControlNetSpec


def apply_controlnet(
    wf: dict[str, Any],
    cn: ControlNetSpec | None,
    image_name: str = "",
) -> str | None:
    """Inject a ControlNet conditioning stage ahead of the sampler.

    Mirrors apply_loras(): pure graph mutation, no I/O, no ComfyUI client.
    Node ids live in the 200-219 range (see module docstring).

    ``image_name`` is passed in already resolved to a server-side filename
    -- this function never looks at ``cn.image_path``, which keeps this
    module I/O-free and keeps the "did we upload?" decision in exactly one
    place (FluxBackend.generate()). The default of "" exists only so the
    ``cn is None`` no-op case is callable without a meaningless placeholder
    argument.

    ARCHITECTURAL INVARIANT: nodes "43" and "44" (FaceDetailer, face and
    hand) are deliberately NOT rewired here and must never be. They keep
    reading the pre-ControlNet ["26", 0] conditioning. FaceDetailer crops a
    detected bounding box out of the full frame and upscales it to
    guide_size before resampling -- a full-frame ControlNet hint (e.g. a
    whole-body pose skeleton) is spatially meaningless on that cropped
    tile and produces garbage (warped features, ghost limbs). See
    docs/superpowers/specs/2026-09-16-flux-controlnet-pose-mode-phase1.md
    section 5 for the full rationale. This is enforced by
    test_apply_controlnet_does_not_rewire_facedetailer in
    tests/test_workflow_graph.py -- do not remove that test to "clean up"
    a future refactor.

    Args:
        wf: The workflow graph dict to mutate in place.
        cn: ControlNet spec to apply, or None for a no-op (byte-identical
            output -- this is the branch the byte-identity regression test
            targets directly).
        image_name: Already-uploaded server-side filename for the
            LoadImage node. Required (non-empty) whenever ``cn`` is not
            None; ignored when ``cn`` is None.

    Returns:
        The node id of the injected ControlNetApplyAdvanced ("203"), or
        None when ``cn`` is None.

    Raises:
        ValueError: If a node id this function needs to inject already
            exists in ``wf`` (via reserve()), or if ``cn`` is not None and
            ``image_name`` is empty (caller bug -- the upload/resolution
            step was skipped).
        KeyError: If template-owned prerequisite nodes "22", "26", "40", or "10"
            are missing from ``wf``.
    """
    if cn is None:
        return None
    if not image_name:
        raise ValueError(
            "apply_controlnet() requires a non-empty image_name when cn is not None "
            "-- the caller must resolve cn.image_name / upload cn.image_path first"
        )

    reserve(wf, "200")
    wf["200"] = {
        "inputs": {"image": image_name},
        "class_type": "LoadImage",
    }

    reserve(wf, "201")
    wf["201"] = {
        "inputs": {"control_net_name": cn.control_net_name},
        "class_type": "ControlNetLoader",
    }

    control_net_input: list[Any] = ["201", 0]
    if cn.union_type is not None:
        reserve(wf, "202")
        wf["202"] = {
            "inputs": {"control_net": ["201", 0], "type": cn.union_type},
            "class_type": "SetShakkerLabsUnionControlNetType",
        }
        control_net_input = ["202", 0]

    # "26" (FluxGuidance), "40" (empty CLIPTextEncode), and "10" (VAELoader)
    # are template-owned prerequisites referenced by id below -- verify
    # presence explicitly since they're only ever read by reference here,
    # never patched.
    _require_node(wf, "26")
    _require_node(wf, "40")
    _require_node(wf, "10")

    reserve(wf, "203")
    wf["203"] = {
        "inputs": {
            "positive": ["26", 0],
            "negative": ["40", 0],
            "control_net": control_net_input,
            "image": ["200", 0],
            "strength": cn.strength,
            "start_percent": cn.start_percent,
            "end_percent": cn.end_percent,
            # /object_info declares "vae" optional for ControlNetApplyAdvanced,
            # and the spec's default plan was to leave it unwired since
            # Union-Pro is documented as pixel-space. Live-pod verification
            # (2026-09-16 E2E smoke test) proved that wrong for this
            # ComfyUI/model combination: comfy/controlnet.py's
            # ControlNetAdvanced.get_control() raises "This Controlnet needs
            # a VAE but none was provided" at sample time -- a runtime error
            # a submit-time /object_info read can't catch. Wire "10" (the
            # template's VAELoader, same node FaceDetailer 43/44 already use)
            # unconditionally rather than leaving this to bite the first
            # real render.
            "vae": ["10", 0],
        },
        "class_type": "ControlNetApplyAdvanced",
    }

    # Only node "22" (BasicGuider) is rewired to the ControlNet-modified
    # conditioning. Nodes "43"/"44" (FaceDetailer) deliberately keep
    # reading ["26", 0] -- see the invariant documented in this function's
    # docstring and spec section 5.
    _patch(wf, "22", "conditioning", ["203", 0])

    return "203"
