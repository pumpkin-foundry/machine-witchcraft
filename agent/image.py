"""FLUX image generation backend, driven by the generic ComfyUI transport."""

import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from PIL import ImageOps

from agent.comfy import ComfyUIClient, ComfyUIError
from agent.models import ControlNetSpec, DetailRegionSpec, FluxJobSpec, LoraSpec
from agent.workflow_graph import (
    apply_base_image,
    apply_controlnet,
    apply_detail_regions,
    apply_loras,
    patch_scalars,
)

logger = logging.getLogger(__name__)

_DEFAULT_WORKFLOW = Path(__file__).parent.parent / "configs" / "flux_api.json"


def _extract_output_ref(outputs: dict[str, Any]) -> dict[str, str]:
    for output_key in ("images", "gifs", "videos"):
        for node_output in outputs.values():
            entries = node_output.get(output_key)
            if entries:
                entry: dict[str, str] = entries[0]
                return entry
    raise ComfyUIError(f"no output found \u2014 outputs keys were: {list(outputs.keys())}")


@dataclass
class FluxBackend:
    client: ComfyUIClient
    workflow_path: Path = field(default=_DEFAULT_WORKFLOW)

    async def generate(
        self,
        spec: FluxJobSpec,
        out_dir: Path,
        loras: Sequence[LoraSpec] = (),
        *,
        face_loras: Sequence[LoraSpec] = (),
        controlnet: ControlNetSpec | None = None,
        detail_regions: Sequence[DetailRegionSpec] = (),
        base_image: Path | None = None,
    ) -> Path:
        """Run one Flux generation job through ComfyUI.

        This module has no knowledge of any specific character -- callers
        (the *_from_json.py runners) are responsible for resolving
        the ``loras`` stack from a character's config (see
        agent/characters.py) before calling this method.

        The ``loras`` sequence is applied as a chain of LoraLoader nodes, one
        per entry, in the exact order given: the first entry's LoraLoader
        sits closest to the base model/clip loaders, and the last entry's
        output feeds the sampler and text encoder. Stack order is therefore
        literally the application order and different orderings can produce
        different results -- callers should choose and document ordering
        intentionally rather than assuming it is commutative.

        When ``controlnet`` is given with an ``image_path`` (rather than an
        already-uploaded ``image_name``), the local file is uploaded via
        ``self.client.upload_image()`` before submit; a failed upload
        aborts the job before ``client.submit`` is ever called.
        ``controlnet=None`` (the default) calls neither ``upload_image``
        nor ``apply_controlnet``'s injection path and produces a graph
        byte-identical to a build with no ControlNet support at all -- see
        tests/test_image.py's byte-identity regression test.

        Args:
            spec: Job specification (prompt, dimensions, sampler settings, seed).
            out_dir: Directory the generated PNG and sidecar JSON are written to.
            loras: Ordered stack of LoRAs to chain ahead of sampling. An empty
                sequence (the default) injects no LoraLoader nodes at all and
                leaves the workflow template's model/clip wiring untouched.
            controlnet: Optional ControlNet spec (pose-mode by default, see
                agent/models.py ControlNetSpec). None (the default) injects
                no ControlNet nodes at all.
            detail_regions: Ordered sequence of deterministic bounding-box
                detail-region inpaint passes (see agent/models.py
                DetailRegionSpec), applied sequentially in pixel space
                after the face/hand detailer chain. Each region costs a
                full extra sampler pass. The empty default (the default)
                injects no 250-299 nodes at all and produces a submitted
                graph byte-identical to a build with no detail-region
                support -- see tests/test_image.py's byte-identity
                regression test. Capped at 5 regions; ``ValueError`` above
                that.
            base_image: Local path to an already-rendered PNG from a
                PREVIOUS job submission, to be inpainted in this job
                instead of rendering a fresh base -- the staged two-pass
                flow (docs/superpowers/specs/
                2026-09-16-flux-pose-derived-detail-regions.md section
                6.2). Uploaded via ``self.client.upload_image()`` (the
                same call ``controlnet.image_path`` uses), then
                ``apply_base_image()`` is called BEFORE
                ``apply_detail_regions()`` -- required, since
                ``apply_detail_regions()`` resolves region 0's pixel
                source by reading node "9"'s current ``images`` input.
                ``None`` (the default) is a no-op: no upload, no node
                "220" injected, byte-identical output to a build with no
                staged-flow support at all.

                STAGED-CANVAS HAZARD: when set, this image's ACTUAL pixel
                dimensions -- not ``spec.width``/``spec.height`` -- are
                used as the canvas for ``apply_detail_regions()``'s
                crop/mask geometry. The staged flow prunes the base chain
                (node "27" never executes), so ``spec.width``/``height``
                are inert here and can silently diverge from the real
                canvas. A mismatch is logged as a warning, not raised.

        Returns:
            Path to the written PNG file.

        Raises:
            ValueError: If a node id this method needs to inject already
                exists in the loaded workflow template; if two or more
                entries in ``loras`` resolve to the same ``comfy_name``;
                if ``len(detail_regions) > 5``; or if ``base_image`` is
                given with an empty ``detail_regions`` -- that would
                submit a job whose entire output is a verbatim copy of its
                input, a pod-billing no-op that looks like success.
            KeyError: If ``controlnet`` is given but the loaded workflow
                template is missing one of its prerequisite nodes ("22",
                "26", "40", "10"); if ``detail_regions`` is non-empty and
                the template is missing "6", "9", "10", "30", or "40"; or
                if ``base_image`` is given and the template is missing "9".
            FileNotFoundError: If ``controlnet.image_path`` or
                ``base_image`` is given and does not exist.
            PIL.UnidentifiedImageError: If ``base_image`` is given and is
                not a file PIL can decode -- raised before
                ``self.client.upload_image()`` is ever called, so a
                corrupt/non-image ``base_image`` fails fast without
                wasting a network upload.
        """
        if base_image is not None and not detail_regions:
            raise ValueError(
                "FluxBackend.generate() received base_image without detail_regions -- "
                "this would submit a job whose entire output is a verbatim copy of its "
                "input, a pod-billing no-op that looks like success. Pass at least one "
                "DetailRegionSpec, or drop base_image and let this job render its own base."
            )
        if base_image is not None and controlnet is not None:
            logger.warning(
                "FluxBackend.generate() received both base_image and controlnet -- "
                "controlnet conditions the base chain, which apply_base_image() prunes "
                "away entirely, so controlnet is a no-op here. This is legal but "
                "pointless; likely a leftover key from a copied job config."
            )

        wf = json.loads(self.workflow_path.read_text())

        apply_loras(wf, loras, face_loras)

        resolved_image_name = ""
        if controlnet is not None:
            if controlnet.image_name:
                resolved_image_name = controlnet.image_name
            else:
                # ControlNetSpec's validator guarantees exactly one of
                # image_name/image_path is set, so image_path is non-None here.
                assert controlnet.image_path is not None
                resolved_image_name = await self.client.upload_image(controlnet.image_path)
            apply_controlnet(wf, controlnet, resolved_image_name)

        resolved_base_image_name = ""
        canvas_width, canvas_height = spec.width, spec.height
        if base_image is not None:
            # STAGED-CANVAS HAZARD (see agent/workflow_graph.py's 220-229
            # module docstring block and spec section 18.5): in the staged
            # flow, apply_base_image() prunes the entire base chain
            # (EmptySD3LatentImage/node "27" never executes), so
            # spec.width/spec.height describe a latent that is never
            # created. The real canvas flowing into apply_detail_regions()
            # is the UPLOADED BASE IMAGE's actual pixel size. Resolve it
            # here, before uploading, using the same file this function
            # already reads for the upload -- this is I/O
            # agent/workflow_graph.py must never do (it stays pure/graph-
            # only), so it belongs in this layer. Opening the file first
            # (PIL.Image.open only reads the header, not the full image)
            # also means a corrupt/non-image base_image fails fast with
            # PIL.UnidentifiedImageError before wasting a network upload.
            # ImageOps.exif_transpose() (not raw .size) is required
            # because ComfyUI's LoadImage node applies EXIF-orientation
            # correction before use -- a base image with EXIF orientation
            # tags 5-8 has raw .size swapped relative to what ComfyUI
            # actually loads, which would silently reintroduce this exact
            # class of bug against the corrected canvas instead of the
            # spec-mismatched one this fix originally closed.
            with PILImage.open(base_image) as base_pil_image:
                canvas_width, canvas_height = ImageOps.exif_transpose(base_pil_image).size

            resolved_base_image_name = await self.client.upload_image(base_image)
            # MUST run before apply_detail_regions() -- see the ordering
            # contract documented on apply_base_image() and in
            # agent/workflow_graph.py's module docstring (220-229 range).
            apply_base_image(wf, resolved_base_image_name)

            if (canvas_width, canvas_height) != (spec.width, spec.height):
                logger.warning(
                    "base_image %s is %dx%d but spec.width/height say %dx%d -- "
                    "spec.width/height are inert in a staged (base_image) job "
                    "because the base chain that would honor them is pruned. "
                    "Detail-region geometry will be computed against the "
                    "former, not the latter.",
                    base_image,
                    canvas_width,
                    canvas_height,
                    spec.width,
                    spec.height,
                )

        # Must run after apply_loras() (resolves region CLIP source from
        # node "6", which apply_loras() may have rewired) and after
        # apply_base_image() (ordering contract above), and before
        # patch_scalars() (width/height must match what patch_scalars()
        # writes to node "27"). Relative order versus apply_controlnet() is
        # not load-bearing -- disjoint node ranges and edges.
        #
        # STAGED-CANVAS HAZARD: canvas_width/canvas_height are NOT always
        # spec.width/spec.height -- see the resolution above. Do not revert
        # this to passing spec.width/spec.height directly.
        apply_detail_regions(
            wf, detail_regions, width=canvas_width, height=canvas_height, seed=spec.seed
        )

        patch_scalars(wf, spec)

        prompt_id = await self.client.submit(wf)
        outputs = await self.client.wait(prompt_id)

        ref = _extract_output_ref(outputs)
        data = await self.client.download(
            filename=ref["filename"],
            subfolder=ref.get("subfolder", ""),
            type_=ref.get("type", "output"),
        )

        await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
        img_path = out_dir / f"{spec.job_id}.png"
        await asyncio.to_thread(img_path.write_bytes, data)

        sidecar_path = out_dir / f"{spec.job_id}.json"
        sidecar = spec.model_dump(mode="json")
        sidecar["prompt_id"] = prompt_id
        if controlnet is not None:
            sidecar["controlnet"] = controlnet.model_dump(mode="json")
            sidecar["controlnet"]["resolved_image_name"] = resolved_image_name
        if detail_regions:
            sidecar["detail_regions"] = [r.model_dump(mode="json") for r in detail_regions]
        if base_image is not None:
            # Provenance chain for the staged flow (spec section 6.2):
            # without this, a pass-2 output has no link back to the pass-1
            # output it was built from, and the audit trail is broken at
            # exactly the point someone will need it (spec section 10,
            # item 12).
            sidecar["base_image"] = str(base_image)
            sidecar["base_image_resolved_name"] = resolved_base_image_name
            # STAGED-CANVAS HAZARD: record the canvas actually used for
            # detail-region geometry (the base image's real, EXIF-corrected
            # pixel size), not spec.width/spec.height -- those are inert in
            # a staged job (see the resolution above) and can silently
            # diverge from this. Without this field, a post-hoc audit of a
            # misplaced detail region has no record of what canvas the
            # crop/mask math was actually computed against.
            sidecar["canvas_width"] = canvas_width
            sidecar["canvas_height"] = canvas_height
        sidecar_path.write_text(json.dumps(sidecar, indent=2))

        return img_path
