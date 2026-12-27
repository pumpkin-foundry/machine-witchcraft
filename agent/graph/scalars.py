"""Scalar patching for ComfyUI Flux workflow graphs."""

from typing import Any

from agent.graph.core import _NODE_MAP, _patch
from agent.models import FluxJobSpec


def patch_scalars(
    wf: dict[str, Any],
    spec: FluxJobSpec,
    *,
    patch_model_sampling_dims: bool = False,
    patch_detailer_denoise: bool = True,
) -> None:
    """Patch job-specific scalar values (prompt, dimensions, sampler settings).

    Args:
        wf: The workflow graph dict to mutate in place.
        spec: Job specification supplying the scalar values to patch.
        patch_model_sampling_dims: When True, also write the job's
            width/height to the ModelSamplingFlux nodes ``"30"`` (and the
            cloned face node ``"199"`` if present), so the
            resolution-dependent shift tracks the latent size (experiment
            E3). Default False keeps the recorded template behaviour (node
            30 stays at the template's 1024x1024), which the golden-parity
            runs compare against. Do not flip the default without a waiver.
        patch_detailer_denoise: When True (legacy default), write
            ``spec.detailer_denoise`` into BOTH detailer nodes ``43`` and
            ``44``. Recipe-driven builds pass False because
            ``configure_detailers`` has already set the face and hand
            denoise independently and this write would clobber one of them.

    Raises:
        KeyError: If a node id in ``_NODE_MAP`` is missing from ``wf`` --
            these ids are template-owned (0-99) and are expected to always
            be present.
    """
    field_values: dict[str, Any] = {
        "prompt": spec.prompt,
        "width": spec.width,
        "height": spec.height,
        "seed": spec.seed,
        "steps": spec.steps,
        "cfg": spec.cfg,
    }
    for field_name, value in field_values.items():
        node_id, key = _NODE_MAP[field_name]
        # GR-29: apply_split_text_encode() swaps node "6" to CLIPTextEncodeFlux,
        # which uses t5xxl/clip_l rather than "text" -- do not inject a stale "text" key.
        if (
            field_name == "prompt"
            and node_id in wf
            and wf[node_id].get("class_type") == "CLIPTextEncodeFlux"
        ):
            continue
        _patch(wf, node_id, key, value)

    # Opt-in (E3): keep ModelSamplingFlux resolution-dependent shift aligned
    # with the sampled latent dimensions (node "30", plus any cloned face-path
    # ModelSamplingFlux node injected by apply_loras()). Off by default for
    # parity with the recorded workflows.
    if patch_model_sampling_dims:
        for sampling_node_id, node in wf.items():
            if sampling_node_id == "30" or node.get("class_type") == "ModelSamplingFlux":
                _patch(wf, sampling_node_id, "width", spec.width)
                _patch(wf, sampling_node_id, "height", spec.height)

    # Detailer pass (face/hand touch-up) is optional in the workflow
    # template -- only patch its intensity if the template has it.
    for detailer_node_id in ("43", "44") if patch_detailer_denoise else ():
        if detailer_node_id in wf:
            _patch(wf, detailer_node_id, "denoise", spec.detailer_denoise)
