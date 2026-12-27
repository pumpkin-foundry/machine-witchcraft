# EXP-001: Flux Union ControlNet Pose Mode for Pose/Composition Pinning

**Status:** Hypothesis — not yet implemented
**Type:** System → local test harness (no `memories_dev.db`/`memories.db` in this repo; see Metrics Required for what stands in for a metrics store here)
**Discovered:** 2026-09-16
**Linked memory:** none provided
**Estimated data collection:** 11 poses × 2 characters × 4 strength values × 3 seeds = 264 renders → ~1 day of cloud GPU time (single-session batch, not session-rate-limited)

---

## Hypothesis

Flux Union ControlNet (Shakker-Labs `FLUX.1-dev-ControlNet-Union-Pro`), operated in its `openpose` conditioning mode and fed a pre-rendered OpenPose skeleton PNG, pins the generated subject's body pose to match the reference skeleton within a strength range of 0.7–0.85 and `end_percent` ≤ 0.8, **without** requiring the depth-map-authoring pipeline the 2026-09-16 architect spec recommended as the primary fix.

Concretely: at strength 0.7–0.85 / end_percent 0.8, the generated pose is a closer visual match (measured against a fixed pose-accuracy rubric, see below) to the reference OpenPose skeleton than the current text-prompt-only baseline, **without** producing (a) unacceptable FaceDetailer/hand-detailer quality regression or (b) unacceptable character-identity drift relative to the same seeds/prompts run without ControlNet.

**Null hypothesis:** Across the tested strength range (0.5 to 1.0 in 4 steps), pose-mode either (a) fails to reliably reproduce the reference pose (rated below "acceptable" on the rubric in >50% of the 11-pose sample at every strength tested), or (b) only achieves acceptable pose match at a strength that also produces unacceptable identity drift or detailer-quality regression — i.e. there is no usable strength/end_percent operating point.

**Why we believe this:** agy's research pass identified that the Union-Pro model exposes an explicit `openpose` control mode (distinct from the depth/canny modes the architect's spec assumed were the only production-quality options), removing the need for a depth-authoring step entirely if it works. This is a genuine disagreement between two research passes (architect spec vs. agy's follow-up), not a refinement of the same finding — so it needs to be tested empirically rather than resolved by re-reading docs. Testing pose-mode first costs one afternoon of rendering against 11 already-downloaded skeleton references; testing depth-mode first requires building a depth-authoring pipeline (extra implementation work) before any measurement is possible. Cheapest disconfirming test first.

---

## Design

| | |
|---|---|
| **Independent variable** | ControlNet `strength` (4 levels: 0.5, 0.7, 0.85, 1.0) × `end_percent` (2 levels: 0.6, 0.8) — 8 cells, tested per pose. `end_percent` is included as a second factor per the architect's specific flagged risk that ControlNet/identity-LoRA interaction should be resolved by lowering `end_percent`, not LoRA strength. |
| **Dependent variable (primary)** | Pose-match score: human-rated 3-point rubric (0 = pose unrecognizable vs. reference / generic composition reproduced, 1 = partial match — major joints correct, limb/torso orientation off, 2 = full match — all rated joint positions within visual tolerance of the reference skeleton). Rated per image by the same rater (Ray) using a fixed side-by-side comparison sheet (skeleton PNG next to output), blind to which strength/end_percent cell produced it where feasible. |
| **Dependent variables (secondary)** | (1) FaceDetailer/hand-detailer visual quality, rated pass/fail against the current baseline (same character, same seed, no ControlNet) — "fail" means visible new artifacts, warping, or detail loss attributable to ControlNet fighting the detailer pass. (2) Identity drift, rated pass/fail: does the character remain recognizably the trained LoRA identity (face shape, key physical descriptors from `CharacterProfile.physical_descriptors`) vs. the no-ControlNet baseline at the same seed. Secondary DVs are diagnostic only — they decide the *fallback threshold*, not whether pose-mode "wins." |
| **Control group** | Current production baseline: same character, same seed, same prompt, **no ControlNet** (text-only pose description in the positive prompt, as currently shipped). One control render per (character, seed) pair. |
| **Test groups** | 8 cells (4 strengths × 2 end_percents) per (pose, character, seed) combination, ControlNet openpose mode active, identical prompt/seed/character/LoRA stack to the matched control. |
| **Confounds to control** | Seed held fixed across control and all 8 ControlNet cells for a given (pose, character) combination — isolates strength/end_percent as the only varying factor. Prompt text held identical (do not simultaneously tune the text pose description away — that would confound "did ControlNet fix it" with "did we also just write a better prompt"). Character/LoRA stack and `lora_strength` held constant across all cells within a run (do not co-vary LoRA strength with ControlNet strength in this experiment — that is explicitly the architect's flagged confound and gets its own follow-up if needed). |
| **Randomisation unit** | Render (one ComfyUI job = one unit). Poses, characters, and seeds are not randomly sampled — this is a full factorial sweep over the fixed 11-pose Civitai pack and the existing character roster, not a randomized behavioral trial. Order of rendering does not need randomising (no human-subject ordering effects) but avoid using the *same* RNG seed as any in-progress unrelated generation batch, to prevent output-file collisions. |

---

## Statistical Design

This is a small-N engineering calibration sweep, not a behavioral A/B test — standard power calculations for session-based re-ask-rate experiments do not apply. Treat it as a factorial parameter sweep with a qualitative acceptance bar, not a hypothesis test with p-values.

| | |
|---|---|
| **Minimum detectable effect** | N/A (not a proportions/means test) — decision is rubric-threshold-based, see Success Criteria |
| **Minimum sample size** | 11 poses × 2 characters (pick 2 from the existing character roster with different `character_type`/style_register to catch style-dependent failure, e.g. one photorealistic human + the non-human/cartoon mascot if present) × 8 cells + 2 control renders per (pose, character) = 11 × 2 × 10 = **220 renders**. This is a hard floor for a defensible read on "does pose-mode work at all" — do not cut poses to save render time; do cut to 1 character if GPU budget is the binding constraint, but flag that single-character results won't generalize to style_register variation. |
| **Significance threshold** | N/A — pass/fail rubric threshold (see Success Criteria), not inferential |
| **Power** | N/A |
| **Analysis method** | Tally pose-match rubric scores (0/1/2) per cell across the 11 poses; report the median and the fraction scoring "2" per (strength, end_percent) cell. Cross-tabulate against the pass/fail secondary DVs to find the best surviving cell. |
| **Stopping rule** | Do not declare a winning strength/end_percent after fewer than the full 11-pose set at that cell — a single pose "working" is not evidence, since some of the 11 reference poses are visually simpler (standing, facing camera) than others (foreshortened limbs, seated with self-occlusion) and will not stress-test the same failure mode. Score all 11 before reading results for any cell. |

---

## Failure Modes to Watch

- [ ] **Novelty effect**: N/A — this is a mechanical image-gen parameter sweep with no human-in-the-loop repeated exposure; novelty/Hawthorne effects don't apply to a rendering pipeline.
- [ ] **Leakage**: Single-process batch rendering — no concurrent-user leakage risk. The only leakage-analog risk is **prompt leakage between cells**: ensure the positive prompt's text pose description is not silently being reused/interpreted differently once ControlNet is added (e.g. if a stray leftover text pose phrase still biases the output, a "pass" could be wrongly attributed to ControlNet). Mitigation: keep the text prompt pose-description wording frozen identical to the control across all cells, so any pose improvement is attributable to ControlNet, not a simultaneous prompt edit.
- [ ] **Metric validity**: The primary DV (human-rated pose match on a 3-point rubric) is a proxy for "does this fix the production failure" — it is closer to the actual failure mode described (pose ignored) than any automated pose-estimation-on-output metric would be *if* rater bias is controlled. Risk: single-rater subjectivity, no inter-rater reliability check. Mitigation noted but not solved: if this experiment is used to justify a large downstream commitment (e.g. rebuilding the whole prompt pipeline around ControlNet), get a second rater on at least the borderline (score=1) cases before finalizing.
- [ ] **Interference**: No other active experiment in this repo touches ControlNet, pose, or the FaceDetailer chain (checked via repo grep — only `agent/workflow_graph.py`'s reserved-but-unimplemented node range 200-219 references ControlNet). No conflict.
- [ ] **Confound**: identity-LoRA × ControlNet interaction is explicitly in-scope as a secondary DV, not a nuisance variable to control away — the architect's spec flagged this as a real risk, so this experiment is designed to surface it (via the `end_percent` factor) rather than assume it away.

---

## Success Criteria

- ✅ **Confirm pose-mode as primary approach if:** at least one (strength, end_percent) cell scores rubric "2" (full pose match) on ≥ 8 of 11 poses (≈73%), AND that same cell has zero secondary-DV "fail" ratings on identity drift and no more than 1 "fail" on detailer quality, across both tested characters.
- ❌ **Reject pose-mode (fall back to architect's depth-ControlNet spec) if:** no cell reaches ≥ 8/11 poses at rubric "2" even at strength 1.0, OR the only cell(s) that do reach that bar also show identity-drift "fail" on either character — this is the specific interaction the architect predicted, and confirms depth-conditioning (which the architect argued has a more mature production track record on Flux) as the correct fallback rather than continuing to tune pose-mode.
- ⚠️ **Inconclusive if:** results are character-dependent — e.g. pose-mode passes cleanly on one character but fails identity-drift only on the other. In that case, do not generalize a pass/fail verdict across the whole character roster; escalate to code-architect with the split result before deciding whether to run per-character strength tuning or fall back wholesale to depth.

---

## Metrics Required

**Already tracked:**
- None — this repo has no `memories.db`/experiment_sessions table; `FluxJobSpec` sidecar JSON (written by `FluxBackend.generate()` in `agent/image.py`) already logs `job_id`, `prompt`, `seed`, `steps`, `cfg`, `detailer_denoise` per render, which is sufficient to reproduce/audit any individual result.

**Needs implementation:**
- **ControlNet node injection**: `agent/workflow_graph.py` currently reserves node ids 200-219 for "a future ControlNet phase. Not implemented yet." (see module docstring, lines 19-20) — this experiment cannot run until that injector exists (`ControlNetLoader` + `ControlNetApplyAdvanced`/equivalent Union-node wiring, taking `strength` and `end_percent` as job-spec fields). This is new-capability work and must go through code-architect spec review before implementation, per this repo's Feature-tier process — it is a schema change (new fields on `FluxJobSpec` or a new `ControlNetSpec` model) and a new workflow-graph node range.
- **Pose-match rubric score field**: no existing sidecar field for a human rating — needs either a manual scoring spreadsheet keyed by `job_id`, or (lighter-weight) a rating appended to each render's sidecar JSON by hand during the review pass. Does not need a DB; a flat CSV/spreadsheet keyed by `job_id` is sufficient for N=220.
- **Reference skeleton → job mapping**: which of the 11 `training/poses/some_good_poses/sgp-1.0/{n}_openpose.png` files was used for each render needs to be recorded (e.g. as a new field on the ControlNet spec, or at minimum in the manual scoring sheet) so pose-match ratings can be cross-referenced later.

---

## Dependencies

- **Blocking implementation work**: ControlNet node injection in `agent/workflow_graph.py` (node range 200-219) and the corresponding `FluxJobSpec`/`ControlNetSpec` schema addition. Per this repo's engineering process, this is Feature-tier (new capability, schema change) and requires a code-architect spec + sql-schema-expert/backend-dev feasibility sign-off before any code is written — do not let this experiment's rendering script jump straight to implementation.
- **Model/asset dependency**: Shakker-Labs `FLUX.1-dev-ControlNet-Union-Pro` checkpoint must be downloaded to the ComfyUI pod's `models/controlnet/` directory (cloud GPU instance, not local) before any render in this experiment can run.
- **Data prerequisite**: 11 OpenPose skeleton PNGs already present locally at `training/poses/some_good_poses/sgp-1.0/{1..11}_openpose.png` (verified: 10 files matched `*_openpose.png` glob in addition to a full-body variant `*_openpose-full.png` per pose — confirm during implementation whether the plain or `-full` variant is the correct ComfyUI input for the Union-Pro node's expected skeleton format, since this changes which file each cell references).
- **No dependency on the depth-ControlNet fallback work** — that only becomes necessary if this experiment rejects pose-mode.

---

## Notes

- This experiment directly operationalizes a live, acknowledged disagreement between two upstream research passes (architect spec, 2026-09-16, vs. agy's follow-up research) rather than treating one as automatically correct. That disagreement is the reason this is worth a formal spec instead of just picking one and building it — a wrong pick here costs a depth-authoring pipeline built on faith.
- The `-full` vs. plain `_openpose.png` skeleton variants in the downloaded pack (e.g. `1_openpose.png` vs `1_openpose-full.png`) were not resolved during spec-writing — confirm at implementation time which one the Union-Pro node's preprocessor/ControlNet expects (full-body skeleton with face/hand keypoints vs. body-only). Using the wrong variant could look like a pose-mode failure when it's actually an input-format mismatch — check this before concluding the experiment.
- Research check: ControlNet pose-conditioning behavior on diffusion transformer architectures (Flux is DiT-based, unlike the UNet-based SD1.5/SDXL models most ControlNet literature and tooling was built against) is a known area of active community/vendor documentation rather than deep academic literature — Shakker Labs' own model card and community usage threads (strength/end_percent tuning guidance) are the primary sources here, not peer-reviewed papers. No separate research subagent pass was run for this spec since the relevant "prior work" is vendor documentation already summarized by agy's research pass and cited in the hypothesis above, not an academic literature gap. If the fallback to depth-ControlNet is triggered, that spec should similarly ground itself in the original architect spec's citations rather than re-deriving from scratch.
