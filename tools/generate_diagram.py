#!/usr/bin/env python3
"""Generate the LLM Judge Workflow architecture diagram.

Renders a clean, dark-themed architecture diagram of the LLM judge review
loop (Claude Code -> Gemini + Mistral -> Cross-Analysis -> Priority Fix List)
and saves it as a high-DPI PNG suitable for sharing on LinkedIn.

The diagram is drawn purely with matplotlib primitives (no graphviz / no
external dependencies), so it runs anywhere matplotlib is installed.

Usage:
    python3 tools/generate_diagram.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Use a non-interactive backend so the script runs headless (no display).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# --- Theme constants ---------------------------------------------------------
# Centralized palette so the look can be re-tuned in one place.
BG_COLOR = "#1a1a2e"  # Dark navy background
TEXT_COLOR = "#ffffff"  # Primary white text
SUBTITLE_COLOR = "#9aa0b4"  # Muted gray for secondary text
ARROW_COLOR = "#d6d9e6"  # Light gray arrows / connectors
LABEL_COLOR = "#c4c8da"  # Slightly dimmer text for edge labels

# Per-node accent colors (box fill).
CLAUDE_PURPLE = "#7c3aed"
GEMINI_BLUE = "#1a73e8"
MISTRAL_ORANGE = "#ff7000"
ANALYSIS_TEAL = "#0f766e"

# Subtle lighter border drawn around each box for definition on dark bg.
BORDER_COLOR = "#ffffff"
BORDER_ALPHA = 0.18

FONT_FAMILY = "DejaVu Sans Mono"  # Monospace, ships with matplotlib.

# Canvas geometry. We work in a 0..100 (x) by 0..100 (y) coordinate space and
# let figure size + DPI control the final pixel dimensions (1200x800 @ 150dpi).
FIG_WIDTH_IN = 8.0
FIG_HEIGHT_IN = 5.333
FIG_DPI = 150

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "llm-judge-architecture.png"


def _draw_box(
    ax: plt.Axes,
    *,
    cx: float,
    cy: float,
    width: float,
    height: float,
    color: str,
    title: str,
    subtitle: str = "",
) -> None:
    """Draw a single rounded-rectangle node with title and optional subtitle.

    Args:
        ax: Target axes to draw onto.
        cx: Box center x in the 0..100 coordinate space.
        cy: Box center y in the 0..100 coordinate space.
        width: Box width in coordinate units.
        height: Box height in coordinate units.
        color: Fill (accent) color of the box.
        title: Bold primary label, centered.
        subtitle: Optional smaller descriptive lines (use ``\\n`` to wrap).
    """
    x0 = cx - width / 2
    y0 = cy - height / 2

    # Rounded rectangle. mutation_scale tunes corner radius.
    box = FancyBboxPatch(
        (x0, y0),
        width,
        height,
        boxstyle="round,pad=0.0,rounding_size=1.6",
        linewidth=1.4,
        edgecolor=(1, 1, 1, BORDER_ALPHA),
        facecolor=color,
        mutation_aspect=1.0,
        zorder=2,
    )
    ax.add_patch(box)

    # Title: nudged up if there's a subtitle so the block stays vertically
    # centered as a unit.
    title_dy = 1.6 if subtitle else 0.0
    ax.text(
        cx,
        cy + title_dy,
        title,
        ha="center",
        va="center",
        color=TEXT_COLOR,
        fontsize=11,
        fontweight="bold",
        family=FONT_FAMILY,
        zorder=3,
    )
    if subtitle:
        ax.text(
            cx,
            cy - 2.1,
            subtitle,
            ha="center",
            va="center",
            color=TEXT_COLOR,
            fontsize=6.8,
            family=FONT_FAMILY,
            alpha=0.92,
            zorder=3,
            linespacing=1.35,
        )


def _draw_arrow(
    ax: plt.Axes,
    *,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.0),
    label_ha: str = "center",
) -> None:
    """Draw a clean arrow between two points with an optional edge label.

    Args:
        ax: Target axes to draw onto.
        start: (x, y) tail of the arrow in coordinate units.
        end: (x, y) head of the arrow in coordinate units.
        label: Optional text rendered near the arrow midpoint.
        label_offset: (dx, dy) applied to the label position for placement.
        label_ha: Horizontal alignment for the label text.
    """
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.6,
        color=ARROW_COLOR,
        shrinkA=2,
        shrinkB=2,
        zorder=1,
    )
    ax.add_patch(arrow)

    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha=label_ha,
            va="center",
            color=LABEL_COLOR,
            fontsize=6.6,
            family=FONT_FAMILY,
            zorder=3,
            linespacing=1.3,
        )


def build_figure() -> plt.Figure:
    """Construct the full diagram figure.

    Returns:
        The composed matplotlib Figure (not yet saved).
    """
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=FIG_DPI)
    fig.patch.set_facecolor(BG_COLOR)

    ax = fig.add_axes([0, 0, 1, 1])  # Fill the whole figure.
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_facecolor(BG_COLOR)
    ax.axis("off")

    # --- Title block ---------------------------------------------------------
    ax.text(
        50,
        95.5,
        "LLM Judge Workflow",
        ha="center",
        va="center",
        color=TEXT_COLOR,
        fontsize=19,
        fontweight="bold",
        family=FONT_FAMILY,
    )
    ax.text(
        50,
        90.5,
        "Gemini + Mistral + Claude Code",
        ha="center",
        va="center",
        color=SUBTITLE_COLOR,
        fontsize=9,
        family=FONT_FAMILY,
    )

    # --- Layout coordinates --------------------------------------------------
    # Vertical band centers (top -> bottom).
    y_claude = 81
    y_judges = 62
    y_analysis = 41
    y_fixlist = 22
    y_loop = 8

    # Horizontal lanes for the two parallel judges.
    x_left = 28  # Gemini lane
    x_right = 72  # Mistral lane
    x_center = 50

    box_w = 30
    box_h = 11

    # --- Nodes ---------------------------------------------------------------
    _draw_box(
        ax,
        cx=x_center,
        cy=y_claude,
        width=box_w,
        height=box_h,
        color=CLAUDE_PURPLE,
        title="Claude Code",
    )
    _draw_box(
        ax,
        cx=x_left,
        cy=y_judges,
        width=box_w,
        height=box_h + 2,
        color=GEMINI_BLUE,
        title="Gemini / agy",
        subtitle="tmux send-keys\nLive terminal",
    )
    _draw_box(
        ax,
        cx=x_right,
        cy=y_judges,
        width=box_w,
        height=box_h + 2,
        color=MISTRAL_ORANGE,
        title="Mistral Large",
        subtitle="Direct API call\nHeadless parallel",
    )
    _draw_box(
        ax,
        cx=x_center,
        cy=y_analysis,
        width=box_w + 8,
        height=box_h + 2,
        color=ANALYSIS_TEAL,
        title="Cross-Analysis",
        subtitle="Both flagged = must fix\nUnique findings surfaced",
    )
    _draw_box(
        ax,
        cx=x_center,
        cy=y_fixlist,
        width=box_w + 8,
        height=box_h,
        color=CLAUDE_PURPLE,
        title="Priority Fix List",
        subtitle="back to Claude Code",
    )

    # Loop node rendered as plain text (not a heavy box) to read as terminal.
    ax.text(
        x_center,
        y_loop,
        "[ loop ]",
        ha="center",
        va="center",
        color=ARROW_COLOR,
        fontsize=10,
        fontweight="bold",
        family=FONT_FAMILY,
        zorder=3,
    )

    # --- Edges ---------------------------------------------------------------
    # Helper anchors for box edges.
    claude_bottom = y_claude - box_h / 2
    judges_top = y_judges + (box_h + 2) / 2
    judges_bottom = y_judges - (box_h + 2) / 2
    analysis_top = y_analysis + (box_h + 2) / 2
    analysis_bottom = y_analysis - (box_h + 2) / 2
    fixlist_top = y_fixlist + box_h / 2
    fixlist_bottom = y_fixlist - box_h / 2

    # Claude Code -> fan-out point. Single labeled stem, then split.
    # The stem stops above the label band; a short connector resumes below it
    # so the "commit + mw_request.json" text never overlaps the line.
    fan_y = 69
    label_y = 72.5
    _draw_arrow(
        ax,
        start=(x_center, claude_bottom),
        end=(x_center, label_y + 1.0),
    )
    ax.text(
        x_center,
        label_y,
        "commit + mw_request.json",
        ha="center",
        va="center",
        color=LABEL_COLOR,
        fontsize=6.6,
        family=FONT_FAMILY,
        zorder=3,
    )
    # Horizontal split rail (drawn as two short arrows down into each judge).
    _draw_arrow(ax, start=(x_left, fan_y), end=(x_left, judges_top))
    _draw_arrow(ax, start=(x_right, fan_y), end=(x_right, judges_top))
    # Connector rail between the two split points.
    ax.plot(
        [x_left, x_right],
        [fan_y, fan_y],
        color=ARROW_COLOR,
        linewidth=1.6,
        zorder=1,
    )
    # Short connector from just below the label band down to the split rail.
    ax.plot(
        [x_center, x_center],
        [label_y - 1.2, fan_y],
        color=ARROW_COLOR,
        linewidth=1.6,
        zorder=1,
    )

    # Judges -> merge rail -> Cross-Analysis.
    merge_y = 52
    ax.plot(
        [x_left, x_left],
        [judges_bottom, merge_y],
        color=ARROW_COLOR,
        linewidth=1.6,
        zorder=1,
    )
    ax.plot(
        [x_right, x_right],
        [judges_bottom, merge_y],
        color=ARROW_COLOR,
        linewidth=1.6,
        zorder=1,
    )
    ax.plot(
        [x_left, x_right],
        [merge_y, merge_y],
        color=ARROW_COLOR,
        linewidth=1.6,
        zorder=1,
    )
    _draw_arrow(ax, start=(x_center, merge_y), end=(x_center, analysis_top))

    # Cross-Analysis -> Priority Fix List.
    _draw_arrow(ax, start=(x_center, analysis_bottom), end=(x_center, fixlist_top))

    # Priority Fix List -> loop.
    _draw_arrow(ax, start=(x_center, fixlist_bottom), end=(x_center, y_loop + 2.4))

    return fig


def main() -> None:
    """Build the diagram and write it to the docs directory."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    fig.savefig(
        OUTPUT_PATH,
        dpi=FIG_DPI,
        facecolor=BG_COLOR,
        bbox_inches=None,  # Preserve exact 1200x800 canvas; no auto-crop.
    )
    plt.close(fig)
    print(f"Wrote diagram to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
