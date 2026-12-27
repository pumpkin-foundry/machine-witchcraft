# Spec: `derive_and_render.py` — one-command garment-region derive + render

**Date:** 2026-09-17
**Status:** Proposed — awaiting backend-dev feasibility sign-off on §3 (the `generate_from_json.py` extraction).
**Size:** Small. This is plumbing between three already-implemented, already-specced pieces. If this spec starts growing new mechanisms, something has gone wrong.

**Amends:** nothing. **Does NOT amend:** `docs/superpowers/specs/2026-09-16-clothing-segmentation-regions.md`.

---

## 0. The one-line problem

The staged pass-2 flow is currently three manual steps plus a copy-paste:

```
derive_regions.py --source garment --image <png> --garment upper --garment-text "..." --garment-denoise 0.45
  → eyeball the printed fragment
  → paste "base_image" + "detail_regions" into a job config by hand (or in a scratchpad Python file)
  → generate_from_json.py --config <that config>
```

This has been done by hand, repeatedly, in `scratch/`-grade Python throughout the recent testing sessions. Make it one command.

---

## 1. Scope

### 1.1 In scope

- A new operator script, `derive_and_render.py`, at the repo root next to `derive_regions.py` and `generate_from_json.py`.
- A small, mechanical extraction of `generate_from_json.py`'s `main()` body into an importable `run_job()` (§3), so the wrapper reaches the generation path in-process rather than through a subprocess + temp-JSON round trip.
- Tests for the glue only, with ComfyUI mocked (§6).

### 1.2 Explicitly out of scope — read this before touching anything

- **The derivation rule itself.** `agent/garment_regions.py`'s garment-only-vs-silhouette question is under active investigation in the clothing-segmentation spec (§13–§21 there). This script **calls `derive_upper_garment_region()` / `derive_lower_garment_region()` / `derive_full_garment_region()` unmodified and has no opinion about what they return.** When that investigation lands a revised rule, this script must keep working with zero edits. Do not read the derived bbox, do not validate it against any expected geometry, do not add a "sanity check". The wrapper's only contract with those functions is their signature.
- **Pose-source derivation.** `--source pose` stays in `derive_regions.py`. The staged garment flow is what is being done by hand; the pose flow is not. Add it when someone is doing it by hand.
- **Any pod / SSH / RunPod / tunnel management.** This script assumes ComfyUI is already reachable, exactly as `generate.sh` and `generate_from_json.py` do. `agent.comfy.ComfyUIClient` reads `COMFYUI_URL` (default `http://localhost:8188`); an unset var means the default, and an unreachable endpoint propagates from `agent/comfy.py` unchanged. Do not add a waiter, a retry loop, or a pod check.
- **Region tuning knobs** (`--margin-x`, `--margin-top`, `--margin-bottom`, `--trim`). Those belong to `derive_regions.py`'s inspect-and-paste loop, which is untouched and remains the right tool for tuning. This script is for the committed path, where the function defaults are the answer.
- **Derivation caching, batching, multi-region.** One base image, one region, one render.

---

## 2. Name and CLI

**Name: `derive_and_render.py`.** Two verbs for the two steps; sorts next to `derive_regions.py`, which is the script an operator reaches for immediately before this one.

```
uv run python derive_and_render.py \
  --config prompt_persona2_pass2.json \
  --base-image output/pose3_test/5cf4c3df-....png \
  --garment upper \
  --garment-text "bare bronzed skin, natural skin texture, no clothing, soft studio light" \
  --garment-denoise 0.45 \
  [--profile fashn|atr] \
  [--model-dir PATH] \
  [--workflow configs/flux_api_pod.json]
```

| Flag | Required | Notes |
|---|---|---|
| `--config` | yes | Path to an existing job config JSON. Supplies prompt, seed, cfg, steps, width/height, LoRAs, `character_id`. |
| `--base-image` | yes | Pass-1 rendered PNG. Used **both** as the derivation input and as the job's `base_image`. |
| `--garment` | yes | `upper` \| `lower` \| `full`. **No default** — `derive_regions.py` has one (`upper`), and that default is a wart, not a precedent; a flag that silently picks a region is the same class of mistake `--source` was made required to prevent. |
| `--garment-text` | yes | Region-local prompt. |
| `--garment-denoise` | yes | Load-bearing; `DetailRegionSpec.denoise` has no default by design. |
| `--profile` | no (`fashn`) | Same choices as `derive_regions.py`. |
| `--model-dir` | no | Parser model directory override. |
| `--workflow` | no | Forwarded verbatim to the generation path, same meaning as `generate_from_json.py --workflow`. |

**Flag names are deliberately identical to `derive_regions.py`'s garment mode** (`--garment`, `--garment-text`, `--garment-denoise`, `--profile`, `--model-dir`) so an operator moving between the two scripts never has to re-learn them. The one divergence is `--base-image` (vs. `derive_regions.py`'s `--image`): here the path lands in the job config's `base_image` key, and naming the flag after the key it sets is worth more than the cross-script symmetry it costs. Say this in the module docstring.

**No `--character-id` flag.** The job config already carries `character_id` and `run_job()` treats it as required. A CLI override would create two sources of truth for which LoRA stack gets applied, and a mismatched override renders the wrong character with no visible error. The config is authoritative. (This is a deliberate deviation from the original request.)

**No `--dry-run`.** That is exactly what `derive_regions.py` already is.

---

## 3. The `generate_from_json.py` extraction — DECISION: do it, it is small and clean

**Verdict: extract. This is a mechanical cut, not a restructure.** I read the file; `main()` is a single ~140-line linear function with exactly one argparse-shaped seam at the top (lines 15–32) and no branching that depends on CLI state other than `args.workflow`. Everything from "resolve `character_id`" to "write the sidecar" is already a pure function of `(config dict, config_path, workflow)`. Cutting it out is a move, not a rewrite, and it makes `generate_from_json.py` *more* testable than it is today (it currently has no direct test file at all).

New signature in `generate_from_json.py`:

```python
async def run_job(
    config: dict[str, Any],
    config_path: Path,
    *,
    workflow: Path | None = None,
    client: ComfyUIClient | None = None,
) -> Path:
```

Contract:

- Body is today's `main()` lines 34–163 verbatim, with `args.workflow` → `workflow` and `config_path` / `config` arriving as parameters instead of being read from disk.
- `config_path` remains the resolution root for the relative `base_image` and `controlnet.image_path` paths (established precedent, `2026-09-16-flux-pose-derived-detail-regions.md` §6.2). It is used **only** for path resolution and error messages; `run_job()` never re-reads it.
- **Client ownership:** `client=None` means `run_job()` constructs a `ComfyUIClient()` and closes it in its own `finally` (today's behavior, unchanged). A caller-supplied client is **not** closed by `run_job()` — the caller owns it. Document this on the parameter; it is the one non-obvious thing in the extraction. Tests supply a mock client this way, mirroring `FluxBackend(client=...)` in `tests/test_image.py`.
- Returns the generated image path. The existing `print()` calls (`Submitting prompt from ...`, `Target Output: ...`, `Image generated successfully at: ...`) **move into `run_job()`** so the UX is identical whichever entry point is used, and `derive_and_render.py` does not reimplement them.
- Exception behavior unchanged: `SystemExit` on missing `character_id`, `ValueError` on malformed `extra_loras` / `controlnet` / `detail_regions`.

`main()` becomes a thin CLI wrapper: parse args → existence check → `json.load` → `await run_job(config, config_path, workflow=Path(args.workflow) if args.workflow else None)`.

**One behavioral change, called out so it is a decision and not an accident:** `main()` currently prints `Error: {path} not found.` and `return`s (exit 0) on a missing config. Keep that in `main()` but make it `raise SystemExit(1)` — a nonzero exit for a missing file. `generate.sh` / `generate_pod.sh` pass through the exit code, and `scratch/batch_gen.py` ignores it, so nothing breaks; a script that reports success after doing nothing is a trap in a batch loop.

**If backend-dev disagrees on feasibility**, the fallback is `subprocess.run([sys.executable, "generate_from_json.py", "--config", <tmp config>])`, which forces the wrapper to serialize a mutated config to a temp file whose parent directory is *not* the original config's parent — silently breaking every relative `base_image` / `controlnet.image_path` in it. That fallback is meaningfully worse, not just less elegant. Flag it in review rather than choosing it quietly.

---

## 4. What `derive_and_render.py` does

1. Parse args (`argparse`, `_build_parser()` shape copied from `derive_regions.py`). Log config to stderr, same `logging.basicConfig(..., stream=sys.stderr, ...)` as `derive_regions.py`, so derivation provenance never pollutes stdout.
2. **Fail fast, before any model load:**
   - `--config` missing → `error: {path} not found` on stderr, exit 2.
   - `--base-image` missing or not a file → `error: base image {path} not found`, exit 2.
   - `--garment` outside `{upper, lower, full}` → argparse `choices`, exit 2.
   - Config JSON unparseable → let `json.JSONDecodeError` surface with the path in the message; exit 1.
   - **Config contains a `controlnet` key → hard error, exit 2** (see §5).
3. Call the deriver, selected from a literal `{"upper": derive_upper_garment_region, "lower": ..., "full": ...}` map (same shape as `derive_regions._GARMENT_DERIVERS`):

   ```python
   spec = deriver(base_image, args.garment_text, denoise=args.garment_denoise,
                  profile=_PROFILES[args.profile], model_dir=args.model_dir)
   ```

   **No margin/trim/min_* kwargs are passed at all** — not even by reading defaults out of the signature the way `derive_regions.py` does. Passing nothing is what makes this script immune to the ongoing derivation-rule investigation: if a margin default changes, or a parameter is added or removed, this call site does not move. Put that sentence in a comment at the call site.
   `ParserModelNotFoundError` / `GarmentParseError` (including the dress-ambiguity and degenerate-region subclasses) → `error: {e}` on stderr, exit 1, nothing submitted.
4. Mutate the loaded config **in memory only**:
   - `config["base_image"] = str(base_image.resolve())` — absolute, so the `config_path.parent` resolution in `run_job()` is a no-op on it and the flag is interpreted relative to the operator's CWD, which is what they typed it against.
   - `config["detail_regions"] = [spec.model_dump(mode="json")]` — **overwrite** (§5).
   - Nothing else. In particular, **do not touch `width` / `height`.** They are inert in a staged job; `agent/image.py` already logs a warning naming the real canvas, and the sidecar records `canvas_width`/`canvas_height`. Re-deriving them here would duplicate that logic in a second place.
   - **The file on disk is never written.** Provenance is not lost: `FluxBackend.generate()`'s sidecar already records `detail_regions`, `base_image`, `base_image_resolved_name`, `canvas_width`, `canvas_height`, and `run_job()` adds `character_id` and `loras`. Mutating the operator's job config on disk would make the config's meaning depend on which script last ran, which is the exact hazard the file-based workflow exists to avoid.
5. Print the derived region to **stdout** before submitting, as one line, so a failed render still leaves the numbers on screen:
   `derived {garment} region: bbox={...} denoise={...}`
6. `await run_job(config, Path(args.config), workflow=...)`. Its existing prints, including the final `Image generated successfully at: {out_path}`, supply the rest of the UX. Return 0.

Total: roughly 120 lines including the docstring. If it is much more than that, something out-of-scope crept in.

---

## 5. Failure modes and their contracts

| Case | Contract |
|---|---|
| `--base-image` missing / not a file | Checked **before** the deriver is called (the deriver would load a ~256 MB model first). `error: base image {path} not found`, exit 2. |
| `--garment` invalid | `argparse` `choices`, exit 2. No runtime `KeyError` path into the deriver map. |
| Config already has `detail_regions` | **Overwrite the whole list.** The script's contract is "this render's regions were derived from *this* base image." Appending mixes provenance — a hand-authored box derived against a different canvas would ride along silently, and `FluxBackend.generate()` raises at >5 regions, turning a repeated invocation into a late confusing failure. Overwriting is also what the operator is doing by hand today. When the replaced list was non-empty, print `note: replaced {n} existing detail_region(s) from {config}` to stderr so the loss is visible, never silent. |
| Config has a `controlnet` key | **Reject in the wrapper, exit 2**, message: `error: {config} sets 'controlnet', which cannot be combined with a staged base_image render (the base chain ControlNet conditions is pruned) -- use a pass-2 config without it`. `agent/image.py` already raises on this combination, but only *after* the parser model has loaded and the base image has been uploaded. Note that today's real job configs (e.g. `prompt_persona2.json`) **do** carry `controlnet`, so this is the common first-run error, not a corner case; the message has to name the fix. |
| Config missing `character_id`, or malformed `extra_loras` / `controlnet` / `detail_regions` | Unchanged — raised by `run_job()`. Do not re-validate in the wrapper. |
| Parser model directory absent | `ParserModelNotFoundError`'s existing message already carries the fetch command. Print it, exit 1. Do not wrap or reword it. |
| Segmentation finds no / ambiguous / degenerate garment | `GarmentParseError` subclasses → `error: {e}`, exit 1, nothing submitted. |
| `COMFYUI_URL` unset / ComfyUI unreachable | Out of scope. Default `http://localhost:8188`; the connection error propagates from `agent/comfy.py`. No retry, no pod logic (§1.2). |

---

## 6. Test strategy — `tests/test_derive_and_render.py` (+ `tests/test_generate_from_json.py`)

Test the **glue**, not the derivation and not ComfyUI. Mocking pattern is `tests/test_image.py`'s `_make_mock_client()` verbatim; `derive_*_garment_region` is monkeypatched to return a fixed `DetailRegionSpec` so **no test in this file imports `torch`/`transformers` or touches a model file** (the same non-negotiable property the garment spec §4.1 set).

`tests/test_derive_and_render.py`:

1. **Happy path** — tmp config + tmp PNG; assert the deriver was called with `(base_image, text)` and `denoise=`/`profile=`/`model_dir=` and **no margin/trim kwargs**; assert the dict handed to `run_job()` has `detail_regions == [spec.model_dump(mode="json")]` and an absolute `base_image`; assert exit 0.
2. **Overwrite** — config pre-loaded with two hand-authored regions; resulting list has length 1 and is the derived one; the note is emitted.
3. **On-disk config is unchanged** — byte-compare the config file before and after. This is the guard on §4's "in memory only" decision and the one most likely to be broken by a well-meaning future edit.
4. **Missing base image** — exit 2, and the deriver mock was **never called** (proves the ordering, which is the whole point of the check).
5. **`controlnet` present** — exit 2, deriver never called, `client.submit` never called.
6. **Derivation raises `GarmentParseError`** — exit 1, `client.submit` never called.
7. **`--garment` maps to the right function** — three parametrized cases asserting `upper`/`lower`/`full` dispatch to the three distinct derivers. Cheap, and catches the copy-paste bug this dispatch shape invites.

`tests/test_generate_from_json.py` (new, covering the extraction):

8. `run_job()` with a mock client and a monkeypatched `load_character` renders a minimal config and returns the image path; sidecar contains `character_id` and `loras`.
9. A caller-supplied client is **not** closed by `run_job()`; a `None` client path is left to the integration surface (do not assert on a constructor that the test would have to monkeypatch to observe).

**Not tested:** any property of the derived bbox, any margin value, any segmentation behavior — that is `tests/test_garment_regions.py`'s territory and is under active revision. Asserting on geometry here would couple this suite to the open investigation and break it on the next derivation change. Also not tested: real ComfyUI submission.

---

## 7. Rollout

No flag, no migration, no pod change. One new file, one extraction, two new test files. `derive_regions.py` and `generate_from_json.py`'s CLI behavior are unchanged for every existing invocation (except the missing-config exit code, §3). Reversible by deleting `derive_and_render.py` and inlining `run_job()` back into `main()`.

**Acceptance:** one real pass-2 render on the pose3 base image produces an output whose sidecar `detail_regions[0]` is byte-identical to what `derive_regions.py --source garment` prints for the same arguments. That equality — not the quality of the render — is what this spec is accountable for.

---

## 8. What to watch for after implementation

- The mutated `config` dict passed to `run_job()` must be the **loaded** dict, not a re-read one — if a future edit makes `run_job()` re-read `config_path`, the injected regions vanish silently and the job renders as a normal single-pass image that looks plausible. Test 1 is the guard; do not delete it.
- `Path("/abs").resolve()` under a `config_path.parent / ...` join stays absolute — confirm on the first real run that the sidecar's `base_image` is the path the operator typed, not one rooted at the config's directory.
- If the derivation rule changes under the clothing-segmentation investigation, this script should require **zero** edits. If it turns out to need one, that is a signal the wrapper reached into the derivation contract somewhere it should not have — fix the wrapper, not the deriver.
