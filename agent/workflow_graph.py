"""Pure, testable ComfyUI workflow-graph mutation helpers for FluxBackend.

This module owns the node-id namespace for everything Machine Witchcraft
injects into a ComfyUI workflow template at generation time. It is
deliberately kept free of any I/O, ComfyUI client, or character knowledge --
every function here takes a workflow dict (already loaded from JSON) and
mutates or reads it directly, so each piece of graph logic can be unit
tested without a mock HTTP client.

Node-id namespace (documented here so future phases don't collide):

    0-99    Template-owned. These ids belong to whatever the exported
            ComfyUI workflow JSON already contains (CLIPTextEncode, VAE/
            CLIP/UNet loaders, samplers, FaceDetailer chain, etc). Nothing
            in this module may inject a node in this range -- it must only
            ever read/patch inputs on ids the template already defines.
    100-199 LoRA chain (this phase). apply_loras() injects one LoraLoader
            node per stack entry at id str(100 + i).
    200-219 ControlNet (Phase 1, pose mode). apply_controlnet() injects:
              200 LoadImage (the uploaded skeleton/reference PNG)
              201 ControlNetLoader
              202 SetShakkerLabsUnionControlNetType (KJNodes) -- only
                  when ControlNetSpec.union_type is not None; a
                  single-mode ControlNet (e.g. the depth fallback) wires
                  loader -> apply directly and this id stays unused.
              203 ControlNetApplyAdvanced -- stable id whether or not 202
                  is injected. Rewires node "22" (BasicGuider)'s
                  conditioning input to ["203", 0].
            204-219 remain free for this phase.

            ASPECT-RATIO HAZARD: ComfyUI resizes the control hint image to
            the latent's dimensions itself, CENTER-CROPPED when the aspect
            ratio differs. apply_controlnet() does NOT correct for this --
            it has no business resizing caller-supplied assets and doing
            so would require image decoding in this I/O-free module.
            Callers must set FluxJobSpec.width/height to match the
            reference image's aspect ratio; a mismatch silently crops the
            skeleton's head/feet and looks exactly like "pose mode doesn't
            work" when it's actually a caller-side sizing bug.
    250-349 Detail-region crop-and-stitch (Phase 2 shipped a pixel-space
            in-latent chain here; this document -- docs/superpowers/specs/
            2026-09-16-flux-crop-stitch-refinement.md -- SUPERSEDES that
            internals in place, same range, same function name/signature,
            widened from 250-299 to 250-349). apply_detail_regions() now
            unifies Level 3 (operator/pose-derived detail regions) with
            the crop -> upscale -> sample -> paste pattern Level 2
            (FaceDetailer, nodes 43/44) already uses successfully in this
            repo -- see the spec's section 1 framing before touching this
            range. Injects, per region k (0-indexed), 15 nodes at
            base = 250 + 20 * k -- 250-269, 270-289, 290-309, 310-329,
            330-349, max 5 regions. Offsets +15..+19 remain free (one of
            the original +14..+19 free offsets, +14, was claimed by the
            NOISE-MASK/COMPOSITE-MASK DECOUPLING fix below -- see that
            hazard entry):
              +0  ImageCrop (crops the crop-rect -- grown rect plus a
                  crop_padding context ring -- out of the region's pixel
                  SOURCE)
              +1  ImageScale, upscale_method="lanczos" (upscales the crop
                  to the sampled tile size)
              +2  SolidMask (all-zero, TILE-sized destination mask)
              +3  SolidMask (all-one, mask-rect-sized source mask, mask
                  rect expressed in TILE coordinates)
              +4  FeatherMask (feathers the REGION-SIZED mask from +3, in
                  TILE pixels -- see FEATHER-SCALE HAZARD)
              +5  MaskComposite (composites the feathered mask onto the
                  tile-sized destination from +2, operation="add"). This
                  is the FEATHERED tile mask, used ONLY as the paste blend
                  mask at +13 -- see the NOISE-MASK/COMPOSITE-MASK
                  DECOUPLING HAZARD below for why +7 no longer reads this
                  node.
              +6  VAEEncode (encodes the UPSCALED tile, unmodified -- see
                  INPAINT-ENCODE HAZARD below)
              +7  SetLatentNoiseMask (attaches the +14 HARD, unfeathered
                  tile mask as noise_mask -- see the NOISE-MASK/COMPOSITE-
                  MASK DECOUPLING HAZARD below)
              +8  CLIPTextEncode (region-local prompt, region-local CLIP)
              +9  FluxGuidance (region.cfg -> guidance)
              +10 KSampler (cfg hardcoded to 1.0; seed = (seed + 1 + k) %
                  2**64; negative wired to node "40", inert at cfg=1.0)
              +11 VAEDecode (the sampled tile)
              +12 ImageScale, upscale_method="area" (downscales the
                  sampled tile back to the crop rect's native size --
                  "area" going down, "lanczos" going up, on purpose: area
                  is a proper anti-aliased box-average, lanczos downscale
                  rings on a freshly-sampled tile)
              +13 ImageCompositeMasked (pastes the downscaled tile back
                  into the region's pixel SOURCE at the crop rect's
                  origin, resize_source=False -- see RESIZE-SOURCE HAZARD.
                  Mask is the FEATHERED +5 mask, unchanged. This region's
                  output; next region reads this, or node "9" is rewired
                  to it if this is the last region)
              +14 MaskComposite (composites the UNFEATHERED mask-rect-
                  sized mask from +3 directly onto the tile-sized
                  destination from +2, operation="add", no +4 FeatherMask
                  in the chain -- the HARD tile mask fed to +7's noise
                  mask. See the NOISE-MASK/COMPOSITE-MASK DECOUPLING
                  HAZARD below)
            Revisit trigger for adopting the community
            ComfyUI-Inpaint-CropAndStitch pack instead of these 14 core
            nodes (spec section 3.3): non-rectangular/segmentation-derived
            masks entering scope, or outpainting/canvas-extension entering
            scope. Neither is true as of this document. (Clarified by
            docs/superpowers/specs/2026-09-16-clothing-segmentation-
            regions.md section 6.1: segmentation-derived BBOXES, as opposed
            to masks, do not trip this trigger -- bboxes are exactly what
            this range already accepts and tests.)

            RESIZE-SOURCE HAZARD: ImageCompositeMasked.resize_source (+13)
            must be False. True interpolates the SOURCE to the
            DESTINATION's size -- our destination is the full canvas, so
            True blows the sampled tile up to full-canvas size and pastes
            it over the entire frame. A one-boolean catastrophic failure.

            FEATHER-SCALE HAZARD: DetailRegionSpec.feather is in CANVAS
            pixels; FeatherMask (+4) operates in TILE pixels. It must be
            scaled by the per-axis tile scale (_region_crop_geometry())
            before use. Passing region.feather straight through silently
            narrows every feather by the upscale factor and reintroduces a
            visible seam that reads as "crop-and-stitch doesn't blend".

            CROP-BOUNDS HAZARD: ComfyUI's ImageCrop does not validate; it
            slices image[:, y:y+h, x:x+w, :] after only clamping x/y to the
            image bounds. A crop rect running off the canvas silently
            returns a SMALLER tile than requested, with no error, which
            then mismatches the mask and composite coordinates.
            _region_crop_geometry()'s clamps are the only thing preventing
            this -- they are not decoration.

            AXIS-SCALE HAZARD: the tile's x and y scales differ after
            snapping to a multiple of 16 and MUST be computed and applied
            independently. A single shared scale mislocates the mask by up
            to 15 tile-pixels on the short axis -- the single most likely
            arithmetic bug in this range.

            FEATHER-ORDER HAZARD: FeatherMask ramps the BORDERS of the mask
            tensor it receives. It must be applied to the mask-rect-sized
            mask BEFORE MaskComposite (offset +4, before +5), never after.
            Applying it to the tile-sized composited mask is a silent
            no-op -- the ramp multiplies border columns/rows that are
            already 0.0 away from the mask rect and changes nothing. Do
            not "simplify" this by moving FeatherMask after MaskComposite.

            NOISE-MASK/COMPOSITE-MASK DECOUPLING HAZARD: +7's noise mask
            and +13's composite mask must NOT be the same feathered mask
            node. SetLatentNoiseMask (+7) controls how much the sampler is
            allowed to change each pixel during masked sampling;
            ImageCompositeMasked (+13) controls how much of that sampled
            result gets pasted back onto the original. Feeding both from
            the same feathered mask (+5) applies the blend alpha TWICE in
            the feather ring -- net transfer approx alpha^2, not alpha --
            producing a harsher edge than the documented `feather`
            parameter implies, and (paradoxically) making a WIDER feather
            produce a MORE visible seam: a wider ramp is a wider
            partial-denoise band, giving the sampler more room to resolve
            a truncated element into a complete, disconnected object at
            the boundary. The fix is +14, a second, UNFEATHERED
            MaskComposite fed directly from +2/+3 (no +4 FeatherMask in
            its chain) -- +7 reads +14 (hard mask), +13 keeps reading +5
            (feathered mask). Node +2 fans out to two consumers (+5's
            chain and +14) -- one SolidMask output feeding two downstream
            nodes is a normal, supported pattern in ComfyUI's graph model.
            The contract this restores is DECOUPLING, not hardness: a
            fully hard noise mask can still leave a latent-space
            discontinuity at the tile edge. If that surfaces as a new
            artifact, the fix is to give the noise mask its OWN small,
            independent feather (a future, separate parameter) -- do not
            re-couple it to the composite mask by pointing +7 back at +5.
            Pinned by test_apply_detail_regions_noise_mask_composite_mask_decoupled
            in tests/test_workflow_graph.py -- do not remove that test or
            revert +7 to reading +5. Also pinned, structurally and
            resilient to node-id renumbering, by
            test_apply_detail_regions_noise_mask_ancestry_has_no_feathermask
            (walks +7's mask-input ancestry and asserts no FeatherMask node
            appears in it) -- this is the same class of "silent
            re-coupling via refactor" regression the FEATHER-ORDER HAZARD
            above already guards against for the mask-vs-composite
            ordering; do not remove either test to "clean up" a future
            change to this range.

            INPAINT-ENCODE HAZARD: VAEEncodeForInpaint erases masked pixels
            to neutral grey before encoding and is only correct at
            denoise=1.0 -- at any lower denoise it produces a grey smear
            with a hard feather-ring edge that looks exactly like
            "inpainting doesn't work on Flux". This chain uses plain
            VAEEncode + SetLatentNoiseMask instead, so the encoded content
            survives and `denoise` means what it says. Do not reintroduce
            VAEEncodeForInpaint into this range.
    220-229 Staged base image (Phase 3, pose-derived detail regions).
            apply_base_image() injects, when a non-empty image_name is
            given:
              220 LoadImage (an already-uploaded, already-rendered PNG
                  from a PREVIOUS job submission -- see docs/superpowers/
                  specs/2026-09-16-flux-pose-derived-detail-regions.md
                  section 6.2)
            221-229 remain free for this phase.

            ORDERING CONTRACT WITH apply_detail_regions(), AND IT IS
            STRICT: apply_base_image() MUST be called BEFORE
            apply_detail_regions(). apply_detail_regions() resolves
            region 0's pixel source by reading node "9" (SaveImage)'s
            CURRENT ``images`` input at the moment it runs. Called in the
            wrong order, apply_detail_regions() captures the ORIGINAL
            base-chain output as its pixel source, apply_base_image()
            then rewires node "9" to ["220", 0] right after, and the
            submitted job silently inpaints a freshly-generated base
            render instead of the uploaded file -- the same failure class
            as the CLIP-resolution ordering hazard Phase 2 section 4.4
            documents for apply_loras() vs apply_detail_regions(), in a
            new location. Pinned by
            test_apply_base_image_before_detail_regions_wires_pixels_from_220
            and its inverse-order sibling in tests/test_workflow_graph.py
            -- do not remove either.

            STAGED-CANVAS HAZARD: in this flow, the canvas that
            apply_detail_regions() must compute geometry against is the
            UPLOADED BASE IMAGE's actual pixel dimensions -- NOT
            FluxJobSpec.width/height. apply_base_image() prunes the entire
            base chain (EmptySD3LatentImage, node "27", never executes -- see
            the PRUNING PROPERTY below), so spec.width/height describe a
            latent that is never created and can silently diverge from the
            real canvas flowing through node "9". FluxBackend.generate()
            (agent/image.py) is responsible for resolving this: it opens
            the base image (already doing that I/O to upload it) and passes
            ITS size to apply_detail_regions(), falling back to
            spec.width/height only when there is no base image, and warns
            loudly on any mismatch. This module stays I/O-free and cannot
            perform that resolution itself -- confirmed root cause
            (docs/superpowers/specs/2026-09-16-clothing-segmentation-
            regions.md section 18): five amendments of pose3 detail-region
            geometry were computed against the wrong canvas before this was
            found, silently, because nothing warned.

            PRUNING PROPERTY (measured against configs/flux_api.json and
            configs/flux_api_pod.json, not a general ComfyUI guarantee):
            node "9" is the ONLY output node in both templates. ComfyUI's
            executor is demand-driven from output nodes, so once node
            "9"'s ``images`` points at ["220", 0], the entire base chain
            (RandomNoise 25, BasicScheduler 17, BasicGuider 22,
            EmptySD3LatentImage 27, FaceDetailer 43/44) becomes
            unreachable and never executes -- a pass-2 staged job costs
            only the region samplers, not a full base render. If a future
            template adds a second SaveImage/PreviewImage node, this
            pruning silently stops happening and pass 2 quietly doubles in
            cost -- see spec section 9's operational-failure list, item 2.
    400-419 Face-protected skin/garment-texture refine pass (new, per
            docs/superpowers/specs/2026-09-17-face-identity-verification.md
            -- the second half of the identity/texture decoupling design,
            consumed by refine_skin_from_json.py). apply_skin_refine_pass()
            injects 9 nodes at 400-408 (409-419 free):
              400 LoadImage (the Pass 1 output PNG, uploaded by the caller
                  script via ComfyUIClient.upload_image() -- this function
                  never looks at a local path, same I/O-free posture as
                  apply_controlnet()/apply_base_image())
              401 VAEEncode (encodes 400's image, via node "10"'s VAE --
                  this is what makes this pass an img2img REFINE of the
                  existing image's latent, not fresh EmptySD3LatentImage
                  noise; node "27" is left untouched and becomes
                  unreachable once node "13"'s latent_image is repointed,
                  same PRUNING PROPERTY the 220-229 section documents)
              402 UltralyticsDetectorProvider (bbox/face_yolov8m.pt --
                  same model FaceDetailer nodes 43/44 use, for the OPPOSITE
                  purpose: protecting the face instead of refining it)
              403 BboxDetectorSEGS (image=400, bbox_detector=402 --
                  threshold/dilation/crop_factor/drop_size taken verbatim
                  from SkinRefineJobSpec, defaulted to match node "43"'s
                  live-tuned face values) -> SEGS
              404 SegsToCombinedMask (segs=403) -> the RAW, hard,
                  NON-INVERTED face mask. Fans out to two consumers (405
                  and 407) -- one MASK output feeding two downstream nodes
                  is the same supported pattern the 250-349 section's node
                  +2 SolidMask fan-out already documents.
              405 InvertMask (mask=404) -> hard mask, 1 everywhere EXCEPT
                  the face, 0 on the face. Feeds ONLY 406's noise_mask --
                  see the NOISE-MASK/COMPOSITE-MASK-style hazard below.
              406 SetLatentNoiseMask (samples=401, mask=405) -- denoising
                  is only allowed to touch non-face pixels. Patched into
                  node "13" (SamplerCustomAdvanced)'s ``latent_image``
                  input, replacing node "27".
              407 FeatherMask (mask=404, the RAW non-inverted mask --
                  left/top/right/bottom = SkinRefineJobSpec.feather) ->
                  feathered, NON-INVERTED face mask. Feeds ONLY 408's
                  composite mask.
              408 ImageCompositeMasked (destination=["8", 0] the decoded
                  refine-pass output, source=["400", 0] the ORIGINAL Pass 1
                  pixels, mask=["407", 0]) -- pastes the ORIGINAL face back
                  on top of the refine output wherever the feathered mask
                  is nonzero. This is the face-pixel GUARANTEE the whole
                  pass exists for: low denoise + a hard noise mask makes
                  face drift merely unlikely, this composite makes it
                  provably impossible for anything but the feather ring.
                  Patched into node "9" (SaveImage)'s ``images`` input,
                  replacing node "44" -- this also prunes the FaceDetailer
                  chain (43/44) for the same reason the 220-229 section's
                  PRUNING PROPERTY prunes it: nothing downstream of 43/44
                  is an ancestor of node "9" once this rewire happens.

            HARD-VS-FEATHERED MASK HAZARD (this pass's version of the
            250-349 section's NOISE-MASK/COMPOSITE-MASK DECOUPLING hazard,
            same underlying failure mode, different topology since there
            is exactly one region here, not N): 406's noise mask (405,
            derived from 404 with NO FeatherMask in its ancestry) and
            408's composite mask (407, derived from 404 WITH FeatherMask)
            must stay on separate node chains. Collapsing them onto one
            feathered mask reintroduces the alpha^2 double-blend seam the
            250-349 section's hazard entry explains in full. Additionally,
            unlike that section, 405 is INVERTED and 407 is NOT --
            swapping which one feeds which consumer is a second, distinct
            way to break this pass (an inverted composite mask pastes the
            original everywhere EXCEPT the face, and a non-inverted noise
            mask lets the sampler repaint the face instead of protecting
            it) and is exactly backwards from what the pass is for.

            LoRA-ordering note: unlike apply_detail_regions() vs
            apply_loras(), calling order between apply_loras() and
            apply_skin_refine_pass() is NOT load-bearing. apply_loras()
            only ever writes node "6"'s ``clip`` input; this function only
            ever writes node "6"'s ``text`` input (the pass's own prompt).
            Disjoint keys, no read-before-write dependency either way.
    500-519 Hi-res upscale/finishing pass (new, Phase 4 of the pipeline --
            Base generate -> targeted accessory/detail-region pass ->
            skin-texture refine pass -> THIS pass), consumed by
            upscale_from_json.py. Plain pixel-space upscale (lanczos,
            optional ESRGAN-family model via core ComfyUI nodes only) plus
            one full-frame low-denoise Flux pass, reusing the same
            face-protection composite pattern as apply_skin_refine_pass()
            -- "Ultimate SD Upscale"-style tiled upscaling was explicitly
            rejected for this pass; see the CLI/spec docs for why.
            apply_hires_upscale_pass() injects, at 500-511 (512-519 free):
              500 LoadImage (the prior-pass output PNG, uploaded by the
                  caller script -- this function never looks at a local
                  path, same I/O-free posture as apply_skin_refine_pass())
              510 UpscaleModelLoader -- ONLY injected when
                  ``upscale_model`` is not None.
              511 ImageUpscaleWithModel (upscale_model=510, image=500) --
                  ONLY injected when ``upscale_model`` is not None.
              501 ImageScale, upscale_method="lanczos", width/height = the
                  snapped target size from ``_hires_target()`` --
                  ALWAYS injected regardless of ``upscale_model``, since
                  it is what pins the exact snapped target dimensions;
                  reads from 511 when an upscale model was used, or
                  directly from 500 (lanczos-only path) otherwise.
              502 VAEEncode (pixels=501, vae=node "10") -- encodes the
                  upscaled image, the img2img seed latent for this pass.
              503 UltralyticsDetectorProvider (bbox/face_yolov8m.pt,
                  same model apply_skin_refine_pass() reuses) --
                  face_protect="composite" only.
              504 BboxDetectorSEGS (image=501, the UPSCALED image, NOT
                  500 -- see the COMPOSITE-SOURCE-SCALE HAZARD below;
                  dilation/drop_size are SCALED values, threshold/
                  crop_factor are passed verbatim) -- composite only.
              505 SegsToCombinedMask (segs=504) -> the RAW, hard,
                  NON-INVERTED face mask. Fans out to 506 and 508, same
                  supported one-output-two-consumers pattern the 400-419
                  section's node 404 already documents -- composite only.
              506 InvertMask (mask=505) -> hard, INVERTED mask. Feeds
                  ONLY 507's noise_mask -- composite only.
              507 SetLatentNoiseMask (samples=502, mask=506) -- patched
                  into node "13"'s ``latent_image``, replacing node "27"
                  -- composite only.
              508 FeatherMask (mask=505, the RAW non-inverted mask, all
                  four sides = the SCALED feather value) -> feathered,
                  NON-INVERTED mask. Feeds ONLY 509's composite mask --
                  composite only.
              509 ImageCompositeMasked (destination=node "8" -- the
                  decoded output of whatever node "13" now samples,
                  source=501 -- see the COMPOSITE-SOURCE-SCALE HAZARD,
                  mask=508, resize_source=False) -- patched into node
                  "9"'s ``images``, replacing node "44" -- composite
                  only.
            face_protect="none": nodes 503-509 are never injected. Node
            "13"'s ``latent_image`` is repointed straight to 502 (no noise
            mask -- the sampler is free to touch every pixel), and node
            "9"'s ``images`` is repointed to node "8" directly. Node "8"
            is the template's OWN existing VAEDecode of whatever node "13"
            samples (same node apply_skin_refine_pass() reuses as its
            composite destination) -- once "13" is repointed, "8" already
            IS the decoded hires-refined output, so this mode needs no new
            node at all to feed node "9". This is the deliberate design
            choice for the "none"/no-composite case (documented here
            rather than injecting a redundant second VAEDecode at some
            other id, which would be functionally identical but add an
            unnecessary node).

            HI-RES SHIFT HAZARD: node "30" (ModelSamplingFlux)'s
            ``width``/``height`` inputs must be patched to the TARGET
            (upscaled) dimensions INSIDE this function, from
            ``_hires_target()``'s output -- ModelSamplingFlux's shift
            calculation is resolution-dependent, and leaving it patched to
            the base-image resolution while the actual sampled latent is
            hires-sized produces measurably wrong noise scheduling.
            IMPORTANT: the existing patch_scalars() function (used by the
            main generation path) does NOT do this -- it patches node
            "27"'s width/height (the base EmptySD3LatentImage), never node
            "30"'s. That is a latent, pre-existing gap in the main
            generation path, filed here as a follow-up rather than fixed
            -- fixing patch_scalars() is explicitly OUT OF SCOPE for this
            pass; do not touch that function as part of this range.

            COMPOSITE-SOURCE-SCALE HAZARD (sibling to the 250-349 section's
            RESIZE-SOURCE HAZARD): 509's ``source`` input must be 501 (the
            UPSCALED image), never node 500 (the original base-resolution
            LoadImage). 500 and 501 are different pixel dimensions by
            construction (that is the entire point of this pass) -- if 509
            reads 500, ImageCompositeMasked pastes a base-resolution patch
            into a hires-resolution destination, either failing outright
            or producing a mis-scaled, mis-positioned patch depending on
            the ComfyUI build's tolerance for mismatched tensor shapes.
            Same failure family as RESIZE-SOURCE, different node/field.

            FACE-MASK-SCALE HAZARD (this pass's version of the 250-349
            section's FEATHER-SCALE HAZARD -- read that entry first, this
            is the same underlying mistake in a new location):
            ``feather``/``face_bbox_dilation``/``face_drop_size`` arrive as
            BASE-image pixel values (the caller only knows the prior
            pass's real pixel dimensions, not this pass's target size) and
            MUST be scaled into target-resolution pixels inside this
            function before use, by the MEAN of the two axis scale factors
            (``tw / base_width``, ``th / base_height``) -- a single mean
            factor rather than per-axis scaling (unlike the 250-349
            section's AXIS-SCALE HAZARD) because these three values feed
            face-detection/feathering parameters that are not themselves
            axis-aligned rectangles, just scalar pixel counts. Each scaled
            value is ``round()``ed to the nearest int and clamped to
            ``>= 0``. Passing the raw base-pixel values straight through
            silently under-dilates/under-feathers the face protection at
            any scale > 1.0, exactly the same "seam reads as broken
            blending" failure FEATHER-SCALE describes.

            Cross-reference the 400-419 section's HARD-VS-FEATHERED MASK
            HAZARD -- the identical inverted-hard-mask-feeds-noise-mask /
            non-inverted-feathered-mask-feeds-composite split applies here
            between nodes 506/507 (hard, inverted, noise mask) and 508/509
            (feathered, non-inverted, composite mask). Swapping which one
            feeds which is the same second, distinct way to break this
            pass that section documents.

            PRUNING PROPERTY (same mechanism the 220-229 and 400-419
            sections both document, not repeated here in full): rewiring
            node "13"'s ``latent_image`` prunes the original
            EmptySD3LatentImage path (node "27"); rewiring node "9"'s
            ``images`` input prunes the FaceDetailer chain (nodes "43"/
            "44"). Both become unreachable from node "9" (the only output
            node in both templates) once this pass's rewires land.
"""

from agent.graph.controlnet import apply_controlnet as apply_controlnet
from agent.graph.core import _NODE_MAP as _NODE_MAP
from agent.graph.core import _TILE_MULTIPLE as _TILE_MULTIPLE
from agent.graph.core import _patch as _patch
from agent.graph.core import _require_node as _require_node
from agent.graph.core import _snap_up as _snap_up
from agent.graph.core import reserve as reserve
from agent.graph.detail_regions import MAX_DETAIL_REGIONS as MAX_DETAIL_REGIONS
from agent.graph.detail_regions import MAX_REGION_UPSCALE as MAX_REGION_UPSCALE
from agent.graph.detail_regions import _region_crop_geometry as _region_crop_geometry
from agent.graph.detail_regions import _region_rect as _region_rect
from agent.graph.detail_regions import _RegionCrop as _RegionCrop
from agent.graph.detail_regions import apply_detail_regions as apply_detail_regions
from agent.graph.hires import _hires_target as _hires_target
from agent.graph.hires import apply_hires_upscale_pass as apply_hires_upscale_pass
from agent.graph.loras import _build_lora_chain as _build_lora_chain
from agent.graph.loras import apply_loras as apply_loras
from agent.graph.scalars import patch_scalars as patch_scalars
from agent.graph.skin_refine import apply_skin_refine_pass as apply_skin_refine_pass
from agent.graph.staged import apply_base_image as apply_base_image

__all__ = [
    "MAX_DETAIL_REGIONS",
    "MAX_REGION_UPSCALE",
    "_NODE_MAP",
    "_RegionCrop",
    "_TILE_MULTIPLE",
    "_build_lora_chain",
    "_hires_target",
    "_patch",
    "_region_crop_geometry",
    "_region_rect",
    "_require_node",
    "_snap_up",
    "apply_base_image",
    "apply_controlnet",
    "apply_detail_regions",
    "apply_hires_upscale_pass",
    "apply_loras",
    "apply_skin_refine_pass",
    "patch_scalars",
    "reserve",
]
