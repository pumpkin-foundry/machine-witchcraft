# Spec: Deterministic Bounding-Box Detail-Region Inpaint (Phase 2)

**Date:** 2026-09-16
**Author:** code-architect
**Status:** Approved for implementation (pending backend-dev feasibility sign-off per Feature-tier process)
**Supersedes:** the verbal Phase 2 sketch from the 2026-09-16 architect conversation (never written to disk — the same gap that bit Phase 1). Where this document and anyone's recollection of that conversation disagree, this document wins. Two deviations from that sketch are deliberate and are argued in §2.3 and §2.4.
**Depends on:**
- Phase 0 (graph-mutation refactor, dead-CLIPSeg-chain removal) — merged. `agent/workflow_graph.py` with `reserve()`, `apply_loras()`, `patch_scalars()`.
- Phase 1 (ControlNet pose conditioning) — merged. `docs/superpowers/specs/2026-09-16-flux-controlnet-pose-mode-phase1.md`. Phase 1 §5's FaceDetailer invariant is extended, not replaced, by §5 of this document.

**Reserved namespace claimed by this phase:** node ids `250-299` in `agent/workflow_graph.py`, stride 10 per region, max 5 regions.

---

## 1. Scope and non-goals

### 1.1 What this is for

Two concrete, currently-live problems, both of which are the *same* mechanism at two different region sizes:

1. **Clothing removal.** Despite `outfit: "none"` in the job config and explicit nude prompt text, renders keep producing an unrequested bra/panty set. The text prompt and the LoRA stack are not winning this argument. The next lever is a targeted inpaint pass over the torso and hip/pelvis rectangles with a region-local "bare skin, no clothing" prompt at moderate-to-high denoise. Phase 1 made this tractable: ControlNet now pins the pose, so the garment's location on the final composition is predictable enough for a human to author a rectangle once and reuse it across a seed sweep.
2. **Tattoo / decorative placement.** The original motivating case, before the clothing problem surfaced. A small rectangle, a description of the decoration, lower denoise so the underlying body shape and lighting survive.

### 1.2 In scope

- A `DetailRegionSpec` Pydantic model in `agent/models.py`.
- An `apply_detail_regions()` graph mutator in `agent/workflow_graph.py`, node ids `250-299`.
- A keyword-only `detail_regions=` parameter on `FluxBackend.generate()`.
- A `"detail_regions"` job-config key in `generate_from_json.py`.
- Sidecar JSON records the regions used.
- Minimal `witchcraft.py` CLI exposure (§7.3 — deliberately thin).

### 1.3 Explicitly out of scope

- **Any text-to-mask or automatic segmentation model.** See §2.1. This is a hard non-goal, not a "later".
- Automatic derivation of a bbox from the ControlNet skeleton. Tempting — the skeleton has joint coordinates — but it requires image decoding and a joint-parsing step in what is currently an I/O-free module, and it would put pose-geometry knowledge inside a graph mutator. If it is ever built it goes upstream of `bbox`, producing the same four floats, and gets its own spec.
- Non-rectangular masks, per-region masks loaded from a PNG, polygon masks. The rectangle is the point.
- Per-region LoRA swaps, per-region ControlNet, per-region sampler/scheduler choice.
- More than 5 regions. See §4.6.
- Any change to the FaceDetailer chain (nodes `43`/`44`). See §5.
- Any change to `apply_loras`, `apply_controlnet`, `patch_scalars`, or the `0-99` template range.
- Upscaling / Magnific post-processing interaction.

---

## 2. Design decisions, with the alternatives that were rejected

### 2.1 Why a hand-authored bounding box, and why CLIPSeg stays dead

Phase 0 removed a dead CLIPSeg chain. That chain was an attempt at text-prompted zero-shot segmentation — ask a model for a mask of "cleavage" and inpaint whatever it returns. It produced a non-localized, essentially whole-frame mask and failed outright.

The lesson is not "CLIPSeg was the wrong segmentation model." The lesson is that **the operator already knows where the region is, and a model that has to guess introduces a failure mode that is invisible until after the render.** A wrong bbox is obvious in one glance at the mask. A wrong learned mask looks like "the inpaint didn't work" and costs a debugging session every time.

So: the region is four floats, supplied by a human, normalized to the canvas so the same job config survives a resolution change. Deterministic, inspectable, diffable, and unit-testable in pure Python with no model weights involved.

**Do not resurrect CLIPSeg, SAM-with-text, Grounding-DINO, or any other text-to-mask path inside this phase.** If automatic region proposal is ever wanted, it belongs upstream, emitting the same four floats, behind its own spec and its own experiment.

### 2.2 Why the chain hangs off the detailer output, and not off node `8`

Node `9` (`SaveImage`) currently reads `["44", 0]` — the hand detailer, which reads `["43", 0]`, the face detailer, which reads `["8", 0]`, the base `VAEDecode`. Detail regions splice in **after** node `44` and node `9` is rewired to the last region's decode.

Rationale: the detailers fix faces and hands; the regions in scope here are torso, hips, and decoration placement. They do not overlap in practice, and running regions last means the region pass sees the final, detailer-corrected frame. The reverse order would let a detailer re-sample over a freshly inpainted region with the *global* prompt conditioning and partially undo it.

Implementation note: `apply_detail_regions()` does **not** hardcode `["44", 0]` as region 0's pixel source. It reads whatever `wf["9"]["inputs"]["images"]` currently points at and chains off that. Same single-source-of-truth trick as §4.4's CLIP resolution. On both `configs/flux_api.json` and `configs/flux_api_pod.json` this resolves to exactly `["44", 0]` today; the indirection means a template without a detailer chain works without a special case, and there is no second place to update if the template's tail ever changes.

### 2.3 DEVIATION: `VAEEncode` + `SetLatentNoiseMask`, **not** `VAEEncodeForInpaint`

The verbal sketch called for `VAEEncodeForInpaint`. That is wrong for this use case and would have shipped broken.

`VAEEncodeForInpaint` (ComfyUI core, live schema verified on the pod: `pixels: IMAGE, vae: VAE, mask: MASK, grow_mask_by: INT(0..64, default 6)`) does not merely attach a noise mask. Before encoding, it **erases the masked pixels toward neutral grey**:

```python
pixels[:, :, :, i] -= 0.5
pixels[:, :, :, i] *= (1.0 - mask)
pixels[:, :, :, i] += 0.5
```

That node exists to serve inpainting **at `denoise=1.0`**, where the original content is meant to be destroyed. Feed it `denoise=0.45` for a tattoo and the sampler gets 45% of a denoise budget to reconstruct an image from grey mush: the output is a soft grey smear with a hard feather ring around it. This failure looks exactly like "inpainting doesn't work on Flux" and would have consumed a debugging session.

**Decision: `VAEEncode` (plain) → `SetLatentNoiseMask`.** `SetLatentNoiseMask(samples: LATENT, mask: MASK)` attaches the mask as `noise_mask` and leaves the encoded content intact, so `denoise` means what it says and the unmasked surroundings act as context. This is correct for *both* use cases:

- Garment removal at `denoise` 0.65–0.85 keeps the body's silhouette, skin tone, and lighting as context while replacing the garment.
- Decoration placement at `denoise` 0.35–0.55 keeps the underlying anatomy and only writes the decoration onto it.

Consequence: `grow_mask_by` no longer has a node to live on. See §2.4.

### 2.4 DEVIATION: `grow_mask_by` is arithmetic, not a `GrowMask` node; and feather happens **before** compositing

Two related corrections, both of which change the node chain from the verbal sketch.

**(a) `grow_mask_by` is applied to the rectangle, not to the mask tensor.** `GrowMask` performs a morphological dilation. Dilating a filled axis-aligned rectangle by *g* produces the same rectangle inflated by *g* on each side (modulo the `tapered_corners` rounding, which is cosmetically irrelevant under a feather). So the dilation is computed in Python as integer arithmetic on the rect (§4.2) and no `GrowMask` node is injected. This is not a micro-optimization — it makes the grown geometry a pure, directly unit-testable function instead of something only observable by running ComfyUI, and it buys back the node slot that `VAEDecode` needs to keep the stride at 10.

**(b) `FeatherMask` is applied to the region-sized mask, before it is composited onto the canvas.** This is a correctness fix, not a preference. ComfyUI's `FeatherMask` ramps the **borders of the mask tensor it is given**:

```python
for x in range(left):
    output[:, :, x] *= (x + 1.0) / left
```

Applied to a full-canvas mask whose non-zero content is a rectangle somewhere in the middle, it multiplies canvas edge columns that are already `0.0` and does **nothing at all** — a silent no-op that would have made `feather` appear to be an ignored parameter.

Feathering the `rw × rh` `SolidMask` first, then compositing the feathered result at `(px, py)`, produces the intended soft-edged rectangle. Note this ordering is also correct under the opposite reading of `FeatherMask`'s semantics, so the design does not depend on that source reading being right. **Do not "simplify" this by moving `FeatherMask` after `MaskComposite`.**

Consequence for callers: the feather ramp eats *inward* from the grown rectangle's edge. The fully-opaque core is approximately `bbox` inflated by `grow_mask_by` and deflated by `feather`. If `feather > grow_mask_by`, the mask is softer than the authored bbox at its boundary; that is usually what you want for skin, and rarely what you want for a crisp-edged decoration. Documented in the model docstring, not enforced.

### 2.5 Pixel-space chaining between regions (accepted cost)

Region *k* > 0 reads the pixel output of region *k*−1's `VAEDecode`. Each region is therefore a full VAE encode → full-resolution sampler pass → full VAE decode.

The alternative — chaining in latent space, with one `VAEEncode` at the head and one `VAEDecode` at the tail — is cheaper and avoids repeated VAE round-trips. It is **rejected for now** on simplicity grounds: pixel chaining makes every region an identical, self-contained 10-node block generated by one loop body with no head/tail special cases, which is materially easier to generate, test, and read, and lets any intermediate stage be inspected by temporarily repointing node `9`.

The costs are real and are accepted with mitigations:

- **Wall clock / VRAM.** Each region costs roughly one base render. This is the primary justification for the 5-region cap (§4.6).
- **VAE round-trip drift.** Flux's 16-channel VAE is near-lossless for one round trip, but *N* round trips compound across the **entire frame**, including untouched areas. At 1–2 regions this is not visible. If drift is observed at 4–5 regions, the correct fix is the latent-chaining refactor above (which removes the round trips entirely), **not** an `ImageCompositeMasked` restore node — there is no free slot for one at stride 10, and it would paper over the cause.

### 2.6 Flux guidance mapping: `cfg` → `FluxGuidance`, KSampler `cfg` pinned to `1.0`

Flux.1-dev is guidance-distilled. The template expresses this: node `26` is `FluxGuidance(guidance=3.5)` and the `FaceDetailer` nodes `43`/`44` run at `cfg: 1.0` while taking their positive conditioning from node `26`.

The region chain follows that shape exactly: `DetailRegionSpec.cfg` is written to the region's **`FluxGuidance.guidance`**, and the region's `KSampler.cfg` is hardcoded to `1.0`. This mirrors `FluxJobSpec.cfg`, which is already documented as "Classifier-free guidance scale (Flux Guidance, default 3.5)" and is patched onto node `26`'s `guidance` by `patch_scalars`. Keeping the field name `cfg` is a consistency decision; the docstring must state the mapping explicitly because the name is otherwise misleading.

`sampler_name` and `scheduler` are hardcoded to `"euler"` / `"simple"`, matching node `16` (`KSamplerSelect`), node `17` (`BasicScheduler`), and both detailers. Not configurable: there is no evidence any other combination is wanted, and adding two more per-region knobs is YAGNI.

### 2.7 Negative conditioning

`KSampler` requires a `negative` input. The region chain wires it to `["40", 0]` — the template's existing empty-text `CLIPTextEncode`, the same node Phase 1 reused and the same node the detailers use. Because `KSampler.cfg` is `1.0`, the negative branch is inert; the wire exists to satisfy the node's required input, nothing more. **Do not inject a new empty-conditioning node, and do not add a per-region negative prompt field** — at `cfg=1.0` it would be silently ignored, which is the worst possible kind of configuration knob.

(Note: node `40` encodes with the base `["11", 0]` CLIP even when a LoRA stack is present. This is a pre-existing property of the template shared with `43`/`44`, and it is inert for the same `cfg=1.0` reason. Out of scope.)

### 2.8 Region seeds

`DetailRegionSpec` carries no seed field. Region *k*'s `KSampler.seed` is `(seed + 1 + k) % 2**64`, where `seed` is the job seed.

- Deterministic: the same job config reproduces the same render.
- Distinct from the base seed, so a region pass does not re-roll the identical noise pattern that produced the artifact being fixed.
- Within `KSampler`'s live range (`0 .. 18446744073709551615`).

Documented consequence: inserting or reordering regions shifts the seeds of all subsequent regions. Acceptable; the alternative (a per-region seed field) is a knob nobody has asked for.

### 2.9 Live-schema verification

All node classes and input names below were read from the running pod (`https://<POD_ID>-8188.proxy.runpod.net`, `GET /object_info`, 2026-09-16). Do not re-derive; do not guess.

| Class | Required inputs (live) |
|---|---|
| `SolidMask` | `value: FLOAT(0..1, def 1.0)`, `width: INT(1..16384)`, `height: INT(1..16384)` |
| `FeatherMask` | `mask: MASK`, `left: INT(0..16384)`, `top`, `right`, `bottom` |
| `MaskComposite` | `destination: MASK`, `source: MASK`, `x: INT(0..16384)`, `y: INT(0..16384)`, `operation: COMBO[multiply, add, subtract, and, or, xor]` |
| `VAEEncode` | `pixels: IMAGE`, `vae: VAE` |
| `SetLatentNoiseMask` | `samples: LATENT`, `mask: MASK` |
| `CLIPTextEncode` | `text: STRING`, `clip: CLIP` |
| `FluxGuidance` | `conditioning: CONDITIONING`, `guidance: FLOAT(0..100, def 3.5)` |
| `KSampler` | `model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise` |
| `VAEDecode` | `samples: LATENT`, `vae: VAE` |

All are ComfyUI core. **This phase adds zero custom-node dependencies** — unlike Phase 1, which made ComfyUI-KJNodes a hard runtime dependency. That is a deliberate property: pods are ephemeral and rebuilt, and a phase that survives a bare ComfyUI install is worth more than one that does not.

---

## 3. `DetailRegionSpec` — `agent/models.py`

Placed immediately after `ControlNetSpec`, continuing the job-level, character-agnostic, composable-spec grouping (`LoraSpec` → `ControlNetSpec` → `DetailRegionSpec`). `agent/image.py` has no opinion on provenance; it applies whatever it is given.

Name note: `agent/models.py` already contains an unrelated `Region` model (pixel `mask_coords`, used by the legacy `JobSpec.regions` field). `DetailRegionSpec` is deliberately a different name with a different shape and normalized coordinates. **Do not merge them, do not reuse `Region`, and do not "harmonize" the coordinate conventions** — `Region` is legacy and untouched by this phase.

```python
class DetailRegionSpec(BaseModel):
    text: str = Field(min_length=1)
    bbox: tuple[float, float, float, float]
    denoise: float = Field(gt=0.0, le=1.0)
    feather: int = Field(default=16, ge=0, le=512)
    grow_mask_by: int = Field(default=8, ge=0, le=256)
    cfg: float = Field(default=3.5, ge=0.0, le=100.0)
    steps: int = Field(default=20, ge=1, le=200)
```

### Field contracts

- **`text`** — the region-local positive prompt, encoded by the region's own `CLIPTextEncode`. This is *not* appended to the global prompt and the global prompt is *not* prepended to it: the region sampler sees only this text. Keep it descriptive of the region's desired content and its immediate surroundings (e.g. `"bare bronzed skin, natural skin texture, no clothing, soft studio light"`, or a decoration description). `min_length=1` — an empty region prompt means "resample this rectangle against nothing", which is never intended and produces mush.
- **`bbox`** — `(x, y, w, h)` as fractions of the canvas, origin top-left, `x`/`y` the top-left corner. Normalized rather than pixel so one job config survives a resolution change. Validated by `_check_bbox_in_bounds` below.
- **`denoise`** — **required, no default.** This is the load-bearing parameter and the correct value differs by roughly 2× between the two in-scope use cases; a single baked default would be quietly wrong for one of them every time. Forcing the caller to state it is the point. `gt=0.0` because `denoise=0.0` is a silent no-op region — an entire extra sampler pass that changes nothing — which is strictly worse than a validation error (same reasoning as `ControlNetSpec._require_start_before_end`).

  Recommended starting points, to be stated in the docstring:

  | Use case | `denoise` | `feather` | `grow_mask_by` |
  |---|---|---|---|
  | Garment removal (torso, hips) | 0.65 – 0.85 | 24 – 48 | 8 – 16 |
  | Decorative detail / tattoo | 0.35 – 0.55 | 4 – 12 | 2 – 6 |

  These are starting points, not findings. Nothing in this repo has measured them yet.
- **`feather`** — pixels of linear alpha ramp inward from each edge of the grown rectangle, applied at region-mask scale (§2.4b). `0` gives a hard edge, which for skin will show a visible seam. Default `16` is a moderate blend at 1024px.
- **`grow_mask_by`** — pixels the authored rectangle is inflated by on all four sides before masking, clamped to the canvas. Exists so the feather ramp has margin to eat into without pulling the opaque core inside the authored region. Default `8`.
- **`cfg`** — written to the region's **`FluxGuidance.guidance`**, not to `KSampler.cfg` (§2.6). Default `3.5` matches `FluxJobSpec.cfg` and template node `26`.
- **`steps`** — region sampler steps. Default `20` matches the template. `le=200` keeps a fat-fingered value from turning a 5-region job into an overnight run.

### Validator

One `model_validator(mode="after")`, matching `ControlNetSpec`'s style (named, docstringed, raising `ValueError` with the offending values interpolated):

`_check_bbox_in_bounds` — with `x, y, w, h = self.bbox`:

1. `w > 0` and `h > 0`. Zero or negative area → `ValueError`. A zero-area region is a no-op sampler pass; negative is nonsense.
2. `0.0 <= x`, `0.0 <= y`.
3. `x + w <= 1.0` and `y + h <= 1.0`. Out-of-canvas → `ValueError`, not a silent clamp. If the caller's rectangle runs off the frame the caller's mental model of the composition is wrong, and clamping hides that.

The tuple's arity (`w`/`h` missing, or 5 elements) is enforced by the `tuple[float, float, float, float]` annotation itself — Pydantic raises `ValidationError` before the validator runs. Do not hand-roll a length check.

No properties, no methods, no pixel-resolution logic on this model. Pixel geometry needs the canvas dimensions, which the model does not have and must not acquire; it lives in `agent/workflow_graph.py` (§4.2). Keep `agent/models.py` free of both I/O and graph knowledge.

---

## 4. `apply_detail_regions()` — `agent/workflow_graph.py`

Pure function. No I/O, no client, no character knowledge. Mirrors `apply_loras()` / `apply_controlnet()`: mutates the workflow dict in place, calls `reserve()` before every injected id.

```python
MAX_DETAIL_REGIONS = 5


def apply_detail_regions(
    wf: dict[str, Any],
    regions: Sequence[DetailRegionSpec],
    *,
    width: int,
    height: int,
    seed: int,
) -> str | None
```

- Returns the node id of the **last** region's `VAEDecode`, or `None` when `regions` is empty.
- Keyword-only `width`/`height`/`seed` rather than a `FluxJobSpec`: the function needs a canvas and a seed, not a job. Keeping it off `FluxJobSpec` means the geometry can be unit-tested without constructing a UUID-bearing spec, and it makes the "these must match node `27`" contract explicit at the call site instead of implicit.
- `regions` empty → **return immediately, mutate nothing.** Node `9` keeps its current `images` wiring. This is the branch the byte-identity test targets.

### 4.1 Ordering contract (must be documented in the docstring)

`apply_detail_regions()` **must be called after `apply_loras()`** — it resolves the region CLIP source by reading node `6`'s `clip` input, which `apply_loras()` rewires (§4.4). Calling it first silently encodes region prompts with the base CLIP, which is the exact bug class this section exists to prevent.

`width`/`height` **must be the same values `patch_scalars()` writes to node `27`** (i.e. `spec.width`/`spec.height`). A mismatch produces a mask whose dimensions differ from the image `VAEEncode` receives; ComfyUI will either error at sample time or silently mis-align the mask. `FluxBackend.generate()` is the only caller and passes them from the same `spec`, so this is a contract on any future caller, enforced by documentation rather than by a runtime check (the function cannot see node `27`'s post-patch state at call time without ordering coupling that is worse than the hazard).

Position in `generate()`: after `apply_loras()` and after `apply_controlnet()`, before `patch_scalars()`. Relative order versus `apply_controlnet()` is not load-bearing — they touch disjoint node ranges and disjoint edges — but fixing it removes a question.

### 4.2 Rectangle geometry (pure integer arithmetic, the most test-worthy part)

For a region with `bbox = (bx, by, bw, bh)`, canvas `width` × `height`, and `g = grow_mask_by`:

```
x0 = floor(bx * width)
y0 = floor(by * height)
x1 = ceil((bx + bw) * width)
y1 = ceil((by + bh) * height)

x0 -= g;  y0 -= g;  x1 += g;  y1 += g

x0 = max(0, min(x0, width  - 1))
y0 = max(0, min(y0, height - 1))
x1 = max(x0 + 1, min(x1, width))
y1 = max(y0 + 1, min(y1, height))

rw = x1 - x0
rh = y1 - y0
```

Design notes, each of which is a test case:

- **`floor` on the start edge, `ceil` on the end edge — deliberately not `round()`.** Python's `round()` is banker's rounding (`round(0.5) == 0`, `round(1.5) == 2`), which is a genuinely surprising trap in a geometry routine and makes test expectations depend on parity. `floor`/`ceil` gives a single clear contract: **the pixel rectangle always covers at least the requested normalized rectangle.** Never under-covers.
- Floating-point representation may make the rect 1px larger than an exact calculation would (e.g. `0.3 * 1000 == 299.99999999999994`, so `floor` yields `299`). This is consistent with the over-cover contract and is accepted. Do not add epsilon fudging.
- The clamps guarantee `1 <= rw <= width` and `1 <= rh <= height`, satisfying `SolidMask`'s live `min: 1` bound, and `x0, y0 >= 0`, satisfying `MaskComposite`'s live `min: 0` bound. No degenerate region can reach ComfyUI.
- The validator (§3) guarantees `x1 <= width` and `y1 <= height` *before* the grow step, so the clamp only ever engages because of `grow_mask_by`.

Extract this as a module-private helper, `_region_rect(...) -> tuple[int, int, int, int]` returning `(x0, y0, rw, rh)`, so it is directly unit-testable without building a graph.

### 4.3 Node allocation — exactly 10 ids per region

Region *k* (0-indexed) occupies `base = 250 + 10 * k`, i.e. `250-259`, `260-269`, `270-279`, `280-289`, `290-299`. All ten slots are used; there is no spare. A future node in this chain requires re-planning the stride, not squeezing.

Let `SRC` = region *k*'s pixel source (§4.5), `CLIP` = the resolved CLIP ref (§4.4).

| offset | id (k=0) | `class_type` | `inputs` |
|---|---|---|---|
| +0 | `250` | `SolidMask` | `{"value": 0.0, "width": width, "height": height}` |
| +1 | `251` | `SolidMask` | `{"value": 1.0, "width": rw, "height": rh}` |
| +2 | `252` | `FeatherMask` | `{"mask": ["251", 0], "left": f, "top": f, "right": f, "bottom": f}` where `f = region.feather` |
| +3 | `253` | `MaskComposite` | `{"destination": ["250", 0], "source": ["252", 0], "x": x0, "y": y0, "operation": "add"}` |
| +4 | `254` | `VAEEncode` | `{"pixels": SRC, "vae": ["10", 0]}` |
| +5 | `255` | `SetLatentNoiseMask` | `{"samples": ["254", 0], "mask": ["253", 0]}` |
| +6 | `256` | `CLIPTextEncode` | `{"text": region.text, "clip": CLIP}` |
| +7 | `257` | `FluxGuidance` | `{"conditioning": ["256", 0], "guidance": region.cfg}` |
| +8 | `258` | `KSampler` | `{"model": ["30", 0], "seed": (seed + 1 + k) % 2**64, "steps": region.steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["257", 0], "negative": ["40", 0], "latent_image": ["255", 0], "denoise": region.denoise}` |
| +9 | `259` | `VAEDecode` | `{"samples": ["258", 0], "vae": ["10", 0]}` |

Notes:

- `operation: "add"` onto an all-zero destination is a copy. `MaskComposite`'s add clamps to `[0, 1]`, so a feathered source composites unchanged.
- `KSampler.model` is `["30", 0]` (`ModelSamplingFlux`), which `apply_loras()` rewires to the LoRA tail. The region pass therefore inherits the identity LoRA, which is required — an un-LoRA'd inpaint of a torso will not match the character's skin.
- The chain output is always at offset `+9`. Useful mnemonic when reading a submitted graph.

### 4.4 CLIP source resolution — the bug class this must not reintroduce

The region's `CLIPTextEncode` must encode against the **LoRA-modified CLIP** when a LoRA stack is present, not the base `DualCLIPLoader` at `["11", 0]`. Encoding against base CLIP discards the LoRA's text-side adaptation and makes region prompts behave differently from the global prompt for no visible reason.

Resolution mechanism — **read it from node `6`**, do not recompute it:

```python
clip_ref = list(wf["6"]["inputs"]["clip"])
```

`apply_loras()` already sets `wf["6"]["inputs"]["clip"]` to `[last_lora_node_id, 1]` when a stack is present, and leaves it at the template's `["11", 0]` when it is not. Node `6` is the main positive encoder, so this makes the contract precise and self-maintaining: **region text encoders always use the same CLIP source as the main positive prompt.** There is exactly one place that decides what CLIP means, and a future LoRA-chain change cannot desynchronize them.

`list(...)` is not decoration: the ref must be **copied**, not aliased. Assigning the same list object into ten nodes' inputs means a later in-place mutation of one silently rewires all of them, and the bug would only surface as a JSON diff nobody reads.

Do **not** add a `clip_source` parameter for this. An override parameter is an invitation to pass the wrong thing, which is precisely the bug being prevented.

### 4.5 Region chaining and the node `9` rewire

```python
src = list(wf["9"]["inputs"]["images"])          # ["44", 0] on both current templates
for k, region in enumerate(regions):
    base = 250 + 10 * k
    ...                                          # inject the 10 nodes above, using src
    src = [str(base + 9), 0]                     # next region reads this region's VAEDecode
wf["9"]["inputs"]["images"] = src                # via _patch(), see below
```

- Region 0's pixel source is node `9`'s **current** `images` value, captured **before** any injection (§2.2).
- Region *k* > 0 reads `[str(250 + 10 * (k - 1) + 9), 0]`.
- After the loop, node `9` is rewired to the last region's `VAEDecode` using `_patch(wf, "9", "images", src)`, so a missing node `9` raises the same `KeyError` shape as `patch_scalars`. Use `_patch`; do not write a raw subscript.
- Regions are allowed to overlap. Region *k* operates on region *k*−1's output, so overlap composes sequentially and the later region wins in the intersection. This is a documented property, not a bug; ordering is the caller's lever.
- Zero regions → the loop body never runs, `src` is never reassigned, and the function returns before touching node `9`. Explicit early `return None` on `if not regions`, *before* reading node `9` at all, so the empty case does not even require node `9` to exist and is structurally incapable of mutating anything.

### 4.6 Error contracts

Raise **before** any mutation wherever possible, so a rejected call never leaves a half-injected graph:

1. `len(regions) > MAX_DETAIL_REGIONS` → `ValueError` naming the count and the cap, and stating the reason ("each region is a full extra sampler pass"). Checked **first**, before any injection. The cap exists because each region costs roughly one base render in wall clock and peak VRAM (§2.5); unbounded regions turn a typo in a job JSON into an hour-long pod bill.
2. `reserve(wf, node_id)` before every one of the 10 injections → `ValueError` on collision. This is what makes the `250-299` range safe to claim.
3. Template prerequisites `"6"`, `"9"`, `"10"`, `"30"`, `"40"` are referenced by id and must exist → `_require_node` / `_patch` → `KeyError`. Node `44` is **not** required by id; §4.5 reaches it indirectly through node `9`.
4. `width < 1` or `height < 1` → `ValueError`. Cheap, and a zero canvas would produce a `SolidMask` outside its live `min: 1` bound with a much worse downstream error message.

Never swallow. No `try/except` anywhere in this function.

### 4.7 Module docstring update

Replace the current `250-299` entry ("Reserved for a future detail-region-inpaint phase ... Not implemented yet.") with the allocation table's structure: stride 10 per region, offsets `+0..+9` with their class types, max 5 regions, and a one-line pointer to this spec. Also record, in the same voice as Phase 1's `ASPECT-RATIO HAZARD` block, two greppable hazards:

- **`FEATHER-ORDER HAZARD`** — `FeatherMask` ramps the borders of the mask tensor it receives; it must be applied to the `rw × rh` region mask **before** `MaskComposite`, never after. Applying it to the composited full-canvas mask is a silent no-op (§2.4b).
- **`INPAINT-ENCODE HAZARD`** — `VAEEncodeForInpaint` erases masked pixels to grey and is only valid at `denoise = 1.0`. This chain uses `VAEEncode` + `SetLatentNoiseMask` so `denoise` is honored (§2.3).

---

## 5. ARCHITECTURAL INVARIANT: nodes `43` / `44` are untouchable by this phase

**Nodes `43` and `44` (`FaceDetailer`, face and hand respectively) must NOT be rewired by `apply_detail_regions()`, and this phase's per-region conditioning must NOT reach them. Concretely, after `apply_detail_regions()`:**

- `wf["43"]["inputs"]["image"] == ["8", 0]` and `wf["44"]["inputs"]["image"] == ["43", 0]` — unchanged.
- `wf["43"]["inputs"]["positive"] == ["26", 0]` and `wf["44"]["inputs"]["positive"] == ["26", 0]` — unchanged, and in particular never `["257", 0]` or any `25x+7` region `FluxGuidance`.
- `wf["43"]["inputs"]["negative"]` and `wf["44"]["inputs"]["negative"]` remain `["40", 0]`.

This is the same invariant Phase 1 §5 established, extended to this phase's conditioning. Phase 1 §5 anticipated exactly this ("The same reasoning pre-emptively applies to the future detail-region-inpaint phase (`250-299`)"); this section discharges that obligation.

### 5.1 Why — direction 1: detailer conditioning must stay global

`FaceDetailer` crops a detected bounding box out of the full frame, upscales it to `guide_size` (512), and re-samples that tile against whatever conditioning it is given. A region prompt like `"bare bronzed skin, no clothing, natural skin texture"` describes a **torso rectangle**. Handed to the face detailer as its positive conditioning, it is a description of the wrong body part applied to a 512px face crop. The result is not a subtle quality regression — it is a face resampled toward "bare skin texture", which is a distinctively horrible failure.

The general rule: **a cropped-tile re-sampler gets conditioning that describes the whole frame, or conditioning authored specifically for that crop. It never gets another region's conditioning.** Phase 1 established the same rule for ControlNet hints (a full-frame skeleton is spatially meaningless on a face crop). Phase 2's region prompts violate it in the conditioning dimension rather than the spatial one, and are excluded for the same reason.

### 5.2 Why — direction 2: detailers must stay upstream of the region chain

The detailers must also not be moved to run *after* the region chain. `FaceDetailer` re-samples its detected crop against the **global** prompt (`["26", 0]`). If it ran after a garment-removal region, and its hand-detection bbox overlapped the inpainted area, it would re-sample that area against the global prompt — which is the very prompt that has been failing to suppress the garment (§1.1 use case 1). The detailer would partially reinstate exactly what the region pass just removed, intermittently, depending on YOLO detection. An intermittent, detection-dependent partial undo is close to the worst possible failure mode to debug.

Ordering is therefore: base sample → face detailer → hand detailer → region 0 → … → region N−1 → `SaveImage`. Fixed.

### 5.3 Why this needs to be a section and not a comment

A reader will see region chains taking LoRA-modified CLIP from node `6` while nodes `43`/`44` keep base CLIP at `["11", 0]`, and will see region conditioning threaded everywhere except into the detailers. It reads like an oversight. It is not. Guard it four ways:

1. An explicit comment in `apply_detail_regions()` naming `43`/`44` and citing this section.
2. A dedicated regression test, `test_apply_detail_regions_does_not_touch_facedetailer` (§8.2), with its own docstring — not an incidental assertion inside a wiring test.
3. A second assertion of the same property at the `FluxBackend.generate()` level against the captured submitted graph (§8.3), proving nothing downstream re-rewires it.
4. This section, cited by id in the commit message.

Do not delete those tests to "clean up" a future refactor. They are the only thing between a well-meaning simplification and garbage output.

---

## 6. `FluxBackend.generate()` — `agent/image.py`

```python
async def generate(
    self,
    spec: FluxJobSpec,
    out_dir: Path,
    loras: Sequence[LoraSpec] = (),
    *,
    controlnet: ControlNetSpec | None = None,
    detail_regions: Sequence[DetailRegionSpec] = (),
) -> Path
```

Keyword-only, appended after `controlnet`, defaulting to the empty tuple — mirroring `loras: Sequence[LoraSpec] = ()` and `controlnet: ... = None`. The default is the feature flag.

Ordering inside `generate()`:

1. Load + deepcopy template — unchanged.
2. `apply_loras(wf, loras)` — unchanged.
3. ControlNet upload-resolve + `apply_controlnet(...)` — unchanged.
4. **New:** `apply_detail_regions(wf, detail_regions, width=spec.width, height=spec.height, seed=spec.seed)`. No guard needed at the call site — the function's own empty-sequence early return is the guard, and it is what the byte-identity test exercises.
5. `patch_scalars(wf, spec)` — unchanged.
6. Submit / wait / download — unchanged.
7. Sidecar: **when `detail_regions` is non-empty**, add
   `sidecar["detail_regions"] = [r.model_dump(mode="json") for r in detail_regions]`.
   When empty, add no key at all, so sidecars for existing renders stay byte-identical. Same additive convention as `sidecar["controlnet"]`.

**Byte-identity requirement:** with `detail_regions=()`, the submitted graph must be byte-identical to today's and no `250`-`299` key may exist. This is structural (early return), not incidental, and is asserted by a test (§8.3).

Docstring additions: describe `detail_regions` as an ordered sequence applied sequentially in pixel space after the detailer chain, each costing a full extra sampler pass; state the ≤ 5 cap and that `ValueError` is raised above it; state that the empty default injects nothing.

Raises section additions: `ValueError` when `len(detail_regions) > 5` or on a node-id collision in `250-299`; `KeyError` when the template is missing `"6"`, `"9"`, `"10"`, `"30"`, or `"40"`.

---

## 7. Call-chain wiring

### 7.1 `generate_from_json.py`

Optional top-level `"detail_regions"` key: a **list** of region objects. Parsed with the same shape and the same error-wrapping as `"extra_loras"`:

```python
try:
    detail_regions = (
        [DetailRegionSpec.model_validate(r) for r in config["detail_regions"]]
        if "detail_regions" in config
        else []
    )
except Exception as e:
    raise ValueError(f"{config_path}: invalid 'detail_regions' entry: {e}") from e
```

Passed through as `detail_regions=detail_regions`. Absent key → `[]` → today's behavior exactly. JSON arrays coerce to the `tuple[float, float, float, float]` annotation automatically; no manual conversion.

No path resolution is needed (unlike `"controlnet"`, which rewrites a relative `image_path` against the config's parent directory) — this phase references no external files. That is a property worth keeping.

Example job-config fragment (use case 1):

```json
"detail_regions": [
  {
    "text": "bare bronzed skin, natural skin texture, no clothing, soft studio light",
    "bbox": [0.28, 0.30, 0.44, 0.22],
    "denoise": 0.75,
    "feather": 32,
    "grow_mask_by": 12
  },
  {
    "text": "bare bronzed skin, natural skin texture, no clothing, soft studio light",
    "bbox": [0.30, 0.52, 0.40, 0.18],
    "denoise": 0.75,
    "feather": 32,
    "grow_mask_by": 12
  }
]
```

The bbox numbers above are illustrative placeholders for the example only — they are not calibrated against any render and must not be copied into `agent/` as defaults.

Sidecar merge at the end of `main()` already rewrites the sidecar to add `character_id` / `loras`; it reads and re-dumps the file, so `generate()`'s `detail_regions` key survives untouched. No change needed there — but verify it (§10).

### 7.2 Recommended authoring loop (operational, not code)

To author a bbox: render once with `detail_regions` absent, open the PNG, read off the rectangle in pixels, divide by width/height. There is no tooling for this and none should be built in this phase — two use cases do not justify a mask editor. If a third and fourth arrive, that is a separate spec.

### 7.3 `witchcraft.py` CLI — deliberately thin

Lower priority than §6/§7.1 and intentionally minimal. A repeatable structured argument is a poor fit for argparse, and the job-JSON path (§7.1) is the real interface for anything with more than one region.

Add exactly one flag to the `image` subparser:

- `--detail-region` (`action="append"`, `default=None`, repeatable) taking a compact string `x,y,w,h:denoise:text`.

Parse each occurrence into a `DetailRegionSpec` using model defaults for `feather` / `grow_mask_by` / `cfg` / `steps`. Split on the first two `:` only, so `text` may contain colons. On a malformed value raise `SystemExit` with the expected format; let Pydantic produce every range/bounds error — do not re-implement validation in argparse.

Do not add per-field flags (`--detail-region-feather`, etc.): they cannot be associated with a specific repeated region without inventing an index syntax, and that is a CLI design problem this phase does not need to solve. Anyone who needs those knobs uses a job JSON.

---

## 8. Test strategy

### 8.1 `tests/test_models.py`

- Valid construction with only the required fields (`text`, `bbox`, `denoise`); assert defaults `feather == 16`, `grow_mask_by == 8`, `cfg == 3.5`, `steps == 20`.
- `bbox` bounds, each a separate `ValidationError` case: `x < 0`; `y < 0`; `x + w > 1.0`; `y + h > 1.0`.
- Boundary cases that must be **accepted**: `(0.0, 0.0, 1.0, 1.0)` (whole canvas); `(0.9, 0.9, 0.1, 0.1)` (exactly flush to the far edge).
- Zero area → `ValidationError`, tested independently for `w == 0.0` and `h == 0.0`. Negative `w` → `ValidationError`.
- Arity: `bbox=(0.1, 0.1, 0.5)` (missing `h`) → `ValidationError`; `bbox` with 5 elements → `ValidationError`. These prove the annotation is doing the work.
- `denoise` bounds: `0.0` → `ValidationError` (the silent-no-op guard, and the reason `gt` was chosen over `ge` — a test failure here should send someone to §3); `1.01` → `ValidationError`; `1.0` → accepted.
- `text=""` → `ValidationError`.
- `steps=0` → `ValidationError`; `feather=-1` → `ValidationError`.
- Round-trip: `DetailRegionSpec.model_validate(spec.model_dump(mode="json"))` equals the original — this is the sidecar contract.

### 8.2 `tests/test_workflow_graph.py`

Fixture prerequisite: `_MINIMAL_TEMPLATE`'s node `"9"` currently has `"inputs": {}`. It must gain `"images": ["44", 0]`, because §4.5 reads that key. Without it every chaining test fails with a bare `KeyError` and the reason will not be obvious.

**Geometry** (against `_region_rect` directly, no graph):

- Known case: `bbox=(0.25, 0.25, 0.5, 0.5)`, `1024×1024`, `grow_mask_by=0` → `(256, 256, 512, 512)`.
- Non-square canvas: same bbox at `832×1136` → `(208, 284, 416, 568)`. Proves `width` and `height` are not transposed — the classic bug here.
- Over-cover contract: a bbox whose edges land off-pixel is `floor`ed at the start and `ceil`ed at the end, and the resulting rect covers at least the exact-arithmetic rect. Include a case where naive `round()` would differ (an exact `.5` boundary, e.g. `bbox=(0.0, 0.0, 0.0005, 0.0005)` at `1000×1000` → `rw == 1`), so a future "simplify to `round()`" refactor fails.
- Grow clamping: `bbox=(0.0, 0.0, 1.0, 1.0)`, `grow_mask_by=50` → `(0, 0, width, height)`, never negative origin, never larger than the canvas.
- Minimum size: a sub-pixel bbox always yields `rw >= 1` and `rh >= 1`.
- Grow inflates by `g` on **all four** sides when there is room: `bbox=(0.25, 0.25, 0.5, 0.5)`, `1024×1024`, `g=10` → `(246, 246, 532, 532)`.

**Chaining and wiring:**

- `regions=()` → the workflow dict compares equal to a pre-call deepcopy, the return value is `None`, and no `250`-`299` key exists.
- `N == 1` → nodes `250`-`259` exist with exactly the class types and input wiring of §4.3's table; `254.inputs.pixels == ["44", 0]`; `9.inputs.images == ["259", 0]`; return value `"259"`.
- `N == 2` → `250`-`269` exist; `264.inputs.pixels == ["259", 0]` (region 1 reads region 0's decode); `9.inputs.images == ["269", 0]`; region 0's nodes are otherwise unchanged from the `N == 1` case.
- Feather order: `252` is `FeatherMask` with `mask == ["251", 0]`, and `253` is `MaskComposite` with `source == ["252", 0]`. Give this test a docstring citing §2.4b — it is the guard against the silent-no-op refactor.
- `255` is `SetLatentNoiseMask` and **no node in `250-299` has `class_type == "VAEEncodeForInpaint"`**. Docstring cites §2.3.
- Guidance mapping: `257.inputs.guidance == region.cfg` and `258.inputs.cfg == 1.0`. Docstring cites §2.6. This is the test that stops someone "fixing" the apparent mismatch.
- Seeds: with `seed=1000` and 3 regions, the region `KSampler` seeds are `1001, 1002, 1003`, and none equals the job seed.
- Passthrough: `denoise`, `steps`, `text` appear verbatim on the right nodes — not rounded, not reformatted, not concatenated with anything.

**CLIP source:**

- No LoRAs → `256.inputs.clip == ["11", 0]`.
- `apply_loras(wf, [one_lora])` then `apply_detail_regions(...)` → `256.inputs.clip == ["100", 1]`.
- Two LoRAs → `256.inputs.clip == ["101", 1]` (the **last** loader, not the first, not the base). Docstring cites §4.4.
- Two regions with a LoRA stack → `256.inputs.clip` and `266.inputs.clip` are **equal in value but not the same list object** (`is not`). This is the aliasing guard from §4.4.

**Invariant guard** — its own test, `test_apply_detail_regions_does_not_touch_facedetailer`, docstring citing §5:

- After a 2-region call: `wf["43"]["inputs"]` and `wf["44"]["inputs"]` are unchanged from the pre-call deepcopy. Assert the whole inputs dict, not just `positive` — that catches an `image` rewire (§5.2) as well as a conditioning leak (§5.1).
- Additionally assert no node in `43`/`44` references any id in `250-299`.

**Errors:**

- 6 regions → `ValueError` mentioning the cap, **and** no `250`-`299` key was injected (proves the check runs first). Also assert exactly 5 regions is accepted.
- Collision: a template that already contains `"260"`, called with 2 regions → `ValueError` naming `260`.
- Missing node `"9"` with a non-empty `regions` → `KeyError`. Missing node `"9"` with `regions=()` → **no** error (the early return precedes the read).
- Missing `"40"` / `"30"` / `"10"` / `"6"` → `KeyError`.
- `width=0` → `ValueError`.

**Interaction:**

- `apply_loras` + `apply_controlnet` + `apply_detail_regions` together: LoRA terminals (`30.model`, `6.clip`) still point at the last `LoraLoader`; `203.positive` still `["26", 0]`; `22.conditioning` still `["203", 0]`; region nodes intact; `43`/`44` untouched. All three mutators are independent.

### 8.3 `tests/test_image.py`

- `detail_regions=()` → **byte-identity**: `json.dumps(captured[0], sort_keys=True)` matches the no-feature baseline, and no `250`-`299` key exists. Mirror `test_generate_empty_lora_stack_injects_nothing`'s shape exactly.
- `detail_regions=()` → sidecar has no `detail_regions` key.
- One region → the submitted graph contains `250`-`259`, `9.inputs.images == ["259", 0]`, and `254.inputs.pixels == ["44", 0]`; sidecar `detail_regions` is a 1-element list round-tripping to an equal `DetailRegionSpec`.
- `width`/`height` propagation: `spec.width=832, spec.height=1136` → `250.inputs.width == 832` and `250.inputs.height == 1136`, and `27.inputs.width == 832` after `patch_scalars`. This is the §4.1 canvas-agreement contract, asserted at the only layer that can see both.
- 6 regions → `ValueError` and `client.submit` is **never** awaited. A cap that fails after the pod starts working is not a cap.
- FaceDetailer invariant repeated against the captured submitted graph (§5.3 guard 3).

### 8.4 Not tested

- No assertion about image content, garment removal efficacy, tattoo fidelity, or the `denoise` values in §3's table. Those are empirical, human-rated, and belong in an experiment document — not in pytest. If the mechanism works and the render is still wrong, the spec is right and the parameters need a sweep.
- No live-pod integration test. Pods are ephemeral (see CLAUDE.md); a test that needs one is a test that fails on Mondays.
- No test of ComfyUI's own `FeatherMask` / `MaskComposite` semantics. Those are the vendor's; §8.2 tests the wiring order this design depends on, which is the part that is ours.

---

## 9. Rollout and operations

**Deployment.** The feature flag is the parameter itself. `detail_regions=()` is the default at every layer, so merging changes nothing for existing jobs, and the byte-identity tests enforce that claim rather than asserting it.

Order of operations:

1. Merge with CI green — ruff, mypy, pytest, all before any review agent (Iron Gate, zero exceptions).
2. **One-region smoke test at `denoise=1.0`** over a deliberately obvious rectangle (e.g. a quarter of the frame) with an unmistakable prompt. At full denoise the region must be visibly, completely replaced. This proves mask geometry, orientation, and placement in one look — it isolates *where the mask is* from *how strong the effect is*. If the changed area is in the wrong place, transposed, or off by a full axis, it is visible immediately. Do not skip this by going straight to a real region.
3. **Feather verification.** Repeat step 2 with `feather=0` and `feather=64`. The edges must visibly differ. If they are identical, §2.4b's ordering was implemented backwards — that is the single most likely silent implementation error in this phase and it has no other symptom.
4. Only then: use case 1 (garment removal) at the §3 table's starting values, one region, one seed.
5. Then the second region, then a small seed sweep.

**Observability.** No metrics system exists in this repo and none should be added for this. The observable surface is the per-render sidecar JSON, which after this change fully describes every region applied. No SLAs and no alarms: this is a batch pipeline a single operator runs by hand, and inventing an alerting story for it would be theater.

The one number worth watching is **wall clock per render**, already visible from the pod. Expect roughly `(1 + N)` times the current per-render time for `N` regions, plus VAE round-trip overhead. If a 2-region job is not roughly 3× a 0-region job, something is wrong — most likely a region silently no-op'ing.

**Cost.** Regions multiply GPU-minutes on an hourly-billed pod. The 5-region cap is a cost control as much as a correctness one.

**Reversibility.** Fully reversible. Drop the `detail_regions=` argument at call sites and the graph returns to today's shape. No migration; sidecars are additive and read by humans.

---

## 10. Risks

- **Feather applied after compositing (high impact, silent).** `feather` becomes an ignored parameter and every region gets a hard seam that reads as "Flux inpainting just looks like this". Mitigated by §2.4b, the docstring hazard block, the §8.2 ordering test, and rollout step 3. **This is the most likely way this phase ships broken.**
- **`VAEEncodeForInpaint` reintroduced by a well-meaning refactor (high impact, loud-ish).** Grey smear at any `denoise < 1.0`. Mitigated by §2.3, the docstring hazard block, and the §8.2 "no `VAEEncodeForInpaint` node" assertion.
- **Base-CLIP region encoding (medium impact, silent).** Region prompts quietly lose the LoRA's text-side adaptation. Mitigated by §4.4's read-from-node-`6` mechanism and three §8.2 tests.
- **FaceDetailer rewire or conditioning leak (high impact).** See §5. Mitigated by comment, two tests, and that section.
- **Canvas/mask dimension mismatch (medium impact, loud).** `width`/`height` not matching node `27`. Mitigated by §4.1's contract and the §8.3 propagation test; the failure mode is a ComfyUI error at sample time, not silent corruption.
- **The rectangle is simply in the wrong place (medium impact, obvious).** The expected, designed-for failure mode: a human authored a bad bbox. Cheap to see, cheap to fix, which is the entire argument for §2.1. Rollout step 2 separates this from every other cause.
- **Region prompt fights the global composition (medium impact).** A region resampled against only its own text can drift in skin tone, lighting direction, or grain versus the surrounding frame, producing a visible patch. Levers, in order: lower `denoise`, raise `feather`, add the surrounding lighting/grain language to `text`. Do **not** "fix" it by concatenating the global prompt into the region text — a torso rectangle conditioned on a full-scene description reintroduces the whole-frame-prompt-on-a-crop problem from §5.1 at a different node.
- **The garment comes back anyway (medium impact, and the actual open question).** Nothing in this phase guarantees use case 1 succeeds. If the base model reinstates a garment even at `denoise=0.8` inside a tight torso mask, the conclusion is that the model prior, not the mask, is the obstacle — and the next lever is a content LoRA in the stack or an inpaint-specialized checkpoint, which is a different spec. This phase's success criterion is that the **mechanism** works and is controllable, not that a particular render turns out.
- **VAE round-trip drift at high region counts (low impact).** See §2.5. Mitigation, if observed, is the latent-chaining refactor — not a composite-restore node.
- **Pre-existing, out of scope, noted so it is not mistaken for a Phase 2 regression:** `patch_scalars` writes `spec.width`/`spec.height` to node `27` but **not** to node `30` (`ModelSamplingFlux`), whose `width`/`height` stay at the template's `1024`. Non-1024 renders therefore use a stale sampling-shift hint. This predates Phase 2 and is untouched by it. If a non-square smoke render looks subtly off, check this before blaming the region chain. It deserves its own small fix outside this phase.

---

## 11. Success criteria

This phase is done when all of the following hold:

1. CI green: ruff, mypy, pytest.
2. `detail_regions=()` is proven byte-identical by test, at the graph level and the `generate()` level.
3. Rollout steps 2 and 3 pass by eye: the masked area lands where the bbox says, and `feather` demonstrably changes the edge.
4. A 2-region job config runs end to end and its sidecar round-trips back into two equal `DetailRegionSpec`s.
5. Nodes `43`/`44` are provably untouched, at both test layers.

Whether the garment actually disappears is **not** a success criterion for this phase (§10). It is the next experiment.
