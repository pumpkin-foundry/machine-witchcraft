"""Operator script: derive pose- or garment-based DetailRegionSpec bboxes.

See docs/superpowers/specs/2026-09-16-flux-pose-derived-detail-regions.md
section 6.3 (pose path) and docs/superpowers/specs/2026-09-16-clothing-
segmentation-regions.md section 8.2 (garment path, ``--source garment``).
Thin argparse wrapper over agent/pose_regions.py and agent/garment_regions.py
-- no new abstractions. Prints a "detail_regions": [...] JSON fragment ready
to paste into a job config, plus the matching "base_image" line, so pasting
the staged-flow pass-2 config is a single copy. Provenance (the derive_*
INFO log lines) goes to stderr so --json output stays pipeable.

One script, not two, because the operator-facing contract (the JSON
fragment shape, the aspect-ratio guard, provenance to stderr, --json
pipeability) is identical between the pose and garment paths and two
scripts would let it drift (garment spec section 8.2).

``--source`` is REQUIRED and has no default -- this breaks existing
invocations on purpose. The finding of the garment-segmentation spec is
that silently defaulting to joint-anchored geometry is what produced a
confidently-wrong rectangle in the first place; a required flag makes the
choice conscious once per invocation. Passing a pose-only flag with
``--source garment``, or a garment-only flag with ``--source pose``, is a
hard ``parser.error()``, not a silent ignore -- see
``_rejected_cross_mode_flag()``.

Deliberately NOT a "detail_regions_from_pose"/"..._from_garment" job-config
shorthand -- see the pose spec section 6.4 for the full argued reasoning
(tuning-loop speed, inspectability, reproducibility). This script is the
tuning tool; the job config still gets literal pasted numbers.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from pathlib import Path

from agent.garment_regions import (
    ATR_PROFILE,
    FASHN_PROFILE,
    GarmentParseError,
    ParserModelNotFoundError,
    ParserProfile,
    derive_full_garment_region,
    derive_lower_garment_region,
    derive_upper_garment_region,
)
from agent.pose_regions import (
    DEFAULT_MIN_VISIBILITY,
    PoseDetectionError,
    assert_canvas_matches,
    derive_hip_region,
    derive_torso_region,
    detect_joints,
)

_PROFILES: dict[str, ParserProfile] = {"fashn": FASHN_PROFILE, "atr": ATR_PROFILE}

_GARMENT_DERIVERS = {
    "upper": derive_upper_garment_region,
    "lower": derive_lower_garment_region,
    "full": derive_full_garment_region,
}

# Exhaustive cross-mode flag sets (spec section 8.2). Checked against the
# raw argv tokens rather than parsed values, so a flag's own real default
# (e.g. --min-visibility's DEFAULT_MIN_VISIBILITY) never gets confused
# with "the operator explicitly passed this".
_POSE_ONLY_FLAGS: tuple[str, ...] = (
    "--torso-text",
    "--torso-denoise",
    "--hip-text",
    "--hip-denoise",
    "--x-inset",
    "--top-drop",
    "--bottom-extend",
    "--hip-x-inset",
    "--up-extend",
    "--down-extend",
    "--min-visibility",
    "--model",
)
_GARMENT_ONLY_FLAGS: tuple[str, ...] = (
    "--garment-text",
    "--garment-denoise",
    "--garment",
    "--profile",
    "--margin-x",
    "--margin-top",
    "--margin-bottom",
    "--trim",
    "--model-dir",
)


def _rejected_cross_mode_flag(source: str, argv: list[str]) -> str | None:
    """Return the first cross-mode flag token present in ``argv``, if any.

    Args:
        source: The resolved ``--source`` value (``"pose"`` or
            ``"garment"``).
        argv: The raw argv tokens (excluding the program name).

    Returns:
        The offending flag name (e.g. ``"--x-inset"``), or ``None`` if
        every flag present belongs to ``source``'s mode.
    """
    banned = _GARMENT_ONLY_FLAGS if source == "pose" else _POSE_ONLY_FLAGS
    for flag in banned:
        for token in argv:
            if token == flag or token.startswith(flag + "="):
                return flag
    return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Derive pose- or garment-based detail-region bboxes from a photo "
        "or rendered PNG, for pasting into a job config."
    )
    parser.add_argument(
        "--image", type=Path, required=True, help="Path to the reference photo or rendered PNG"
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["pose", "garment"],
        required=True,
        help="Derivation mechanism -- joint-anchored geometry (pose) or "
        "clothing-segmentation geometry (garment). No default: the choice "
        "must be made consciously every invocation.",
    )
    parser.add_argument(
        "--width", type=int, default=None, help="Render canvas width, for the aspect-ratio guard"
    )
    parser.add_argument(
        "--height", type=int, default=None, help="Render canvas height, for the aspect-ratio guard"
    )
    parser.add_argument("--json", action="store_true", help="Emit only the JSON fragment to stdout")

    # --- pose-only flags ---------------------------------------------------
    parser.add_argument(
        "--torso-text",
        type=str,
        default=None,
        help="[pose] Region-local prompt for the torso region",
    )
    parser.add_argument(
        "--torso-denoise", type=float, default=None, help="[pose] Denoise for the torso region"
    )
    parser.add_argument(
        "--hip-text", type=str, default=None, help="[pose] Region-local prompt for the hip region"
    )
    parser.add_argument(
        "--hip-denoise", type=float, default=None, help="[pose] Denoise for the hip region"
    )
    parser.add_argument(
        "--min-visibility",
        type=float,
        default=DEFAULT_MIN_VISIBILITY,
        help="[pose] Minimum joint visibility",
    )
    parser.add_argument(
        "--model", type=Path, default=None, help="[pose] Override the .task model asset path"
    )
    parser.add_argument("--x-inset", type=float, default=None, help="[pose] Torso x_inset override")
    parser.add_argument(
        "--top-drop", type=float, default=None, help="[pose] Torso top_drop override"
    )
    parser.add_argument(
        "--bottom-extend", type=float, default=None, help="[pose] Torso bottom_extend override"
    )
    parser.add_argument(
        "--hip-x-inset", type=float, default=None, help="[pose] Hip x_inset override"
    )
    parser.add_argument(
        "--up-extend", type=float, default=None, help="[pose] Hip up_extend override"
    )
    parser.add_argument(
        "--down-extend", type=float, default=None, help="[pose] Hip down_extend override"
    )

    # --- garment-only flags -------------------------------------------------
    parser.add_argument(
        "--garment-text", type=str, default=None, help="[garment] Region-local prompt"
    )
    parser.add_argument(
        "--garment-denoise", type=float, default=None, help="[garment] Denoise for the region"
    )
    parser.add_argument(
        "--garment",
        type=str,
        choices=["upper", "lower", "full"],
        default="upper",
        help="[garment] Which garment region to derive. Default upper.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=["fashn", "atr"],
        default="fashn",
        help="[garment] Parser model profile. Default fashn.",
    )
    parser.add_argument("--margin-x", type=float, default=None, help="[garment] margin_x override")
    parser.add_argument(
        "--margin-top", type=float, default=None, help="[garment] margin_top override"
    )
    parser.add_argument(
        "--margin-bottom", type=float, default=None, help="[garment] margin_bottom override"
    )
    parser.add_argument(
        "--trim", type=float, default=None, help="[garment] percentile trim override"
    )
    parser.add_argument(
        "--model-dir", type=Path, default=None, help="[garment] Override the parser model directory"
    )

    return parser


def _run_pose(args: argparse.Namespace) -> int:
    if args.width is not None and args.height is not None:
        try:
            assert_canvas_matches(args.image, args.width, args.height)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    try:
        joints = detect_joints(
            args.image, model_path=args.model, min_visibility=args.min_visibility
        )
    except PoseDetectionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    regions: list[dict[str, object]] = []

    if args.torso_text is not None:
        if args.torso_denoise is None:
            print("error: --torso-text requires --torso-denoise", file=sys.stderr)
            return 1
        # Explicit conditional kwargs rather than **dict unpacking: mypy
        # cannot narrow a **dict[str, float] against derive_torso_region()'s
        # mixed-type keyword parameters (x_inset/top_drop/bottom_extend are
        # float, model_path is Path | None), so it flags every unpack site
        # as a potential type mismatch even though no float ever lands on
        # model_path at runtime. Defaults are read from the function's own
        # signature (not hardcoded here) so this script never drifts from
        # agent/pose_regions.py's defaults during the tuning loop.
        _torso_defaults = inspect.signature(derive_torso_region).parameters
        torso_x_inset = (
            args.x_inset if args.x_inset is not None else _torso_defaults["x_inset"].default
        )
        torso_top_drop = (
            args.top_drop if args.top_drop is not None else _torso_defaults["top_drop"].default
        )
        torso_bottom_extend = (
            args.bottom_extend
            if args.bottom_extend is not None
            else _torso_defaults["bottom_extend"].default
        )
        try:
            torso = derive_torso_region(
                args.image,
                args.torso_text,
                denoise=args.torso_denoise,
                joints=joints,
                min_visibility=args.min_visibility,
                x_inset=torso_x_inset,
                top_drop=torso_top_drop,
                bottom_extend=torso_bottom_extend,
            )
        except PoseDetectionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        regions.append(torso.model_dump(mode="json"))

    if args.hip_text is not None:
        if args.hip_denoise is None:
            print("error: --hip-text requires --hip-denoise", file=sys.stderr)
            return 1
        _hip_defaults = inspect.signature(derive_hip_region).parameters
        hip_x_inset = (
            args.hip_x_inset if args.hip_x_inset is not None else _hip_defaults["x_inset"].default
        )
        hip_up_extend = (
            args.up_extend if args.up_extend is not None else _hip_defaults["up_extend"].default
        )
        hip_down_extend = (
            args.down_extend
            if args.down_extend is not None
            else _hip_defaults["down_extend"].default
        )
        try:
            hip = derive_hip_region(
                args.image,
                args.hip_text,
                denoise=args.hip_denoise,
                joints=joints,
                min_visibility=args.min_visibility,
                x_inset=hip_x_inset,
                up_extend=hip_up_extend,
                down_extend=hip_down_extend,
            )
        except PoseDetectionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        regions.append(hip.model_dump(mode="json"))

    if not regions:
        print("error: nothing to derive -- pass --torso-text and/or --hip-text", file=sys.stderr)
        return 1

    _emit(args, regions)
    return 0


def _run_garment(args: argparse.Namespace) -> int:
    if args.garment_text is None or args.garment_denoise is None:
        print(
            "error: --source garment requires --garment-text and --garment-denoise", file=sys.stderr
        )
        return 1

    if args.width is not None and args.height is not None:
        try:
            # Reused from pose_regions (spec section 8.2): agent.garment_regions
            # never sees the render's target width/height, so the aspect-ratio
            # guard lives in the caller for both derivation modes.
            assert_canvas_matches(args.image, args.width, args.height)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    profile = _PROFILES[args.profile]
    deriver = _GARMENT_DERIVERS[args.garment]

    _defaults = inspect.signature(deriver).parameters
    margin_x = args.margin_x if args.margin_x is not None else _defaults["margin_x"].default
    margin_top = args.margin_top if args.margin_top is not None else _defaults["margin_top"].default
    margin_bottom = (
        args.margin_bottom if args.margin_bottom is not None else _defaults["margin_bottom"].default
    )
    trim = args.trim if args.trim is not None else _defaults["trim"].default

    try:
        spec = deriver(
            args.image,
            args.garment_text,
            denoise=args.garment_denoise,
            profile=profile,
            margin_x=margin_x,
            margin_top=margin_top,
            margin_bottom=margin_bottom,
            trim=trim,
            model_dir=args.model_dir,
        )
    except (ParserModelNotFoundError, GarmentParseError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    _emit(args, [spec.model_dump(mode="json")])
    return 0


def _emit(args: argparse.Namespace, regions: list[dict[str, object]]) -> None:
    fragment = {"base_image": str(args.image), "detail_regions": regions}
    if args.json:
        print(json.dumps(fragment, indent=2))
    else:
        print('"base_image":', json.dumps(fragment["base_image"]) + ",")
        print('"detail_regions":', json.dumps(fragment["detail_regions"], indent=2))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(name)s %(levelname)s: %(message)s"
    )

    parser = _build_parser()
    raw_argv = argv if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)

    bad_flag = _rejected_cross_mode_flag(args.source, raw_argv)
    if bad_flag is not None:
        parser.error(f"{bad_flag} is not valid with --source {args.source}")

    if args.source == "pose":
        return _run_pose(args)
    return _run_garment(args)


if __name__ == "__main__":
    raise SystemExit(main())
