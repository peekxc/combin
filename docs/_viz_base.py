"""Shared palette, layout, and SVG primitive helpers for documentation figures."""

from __future__ import annotations

import numpy as np

ORANGE_PALETTE = [
    "#fff7ed",
    "#ffedd5",
    "#fed7aa",
    "#fdba74",
    "#fb923c",
    "#f97316",
    "#ea580c",
    "#c2410c",
    "#9a3412",
    "#7c2d12",
]

ORANGE_TEXT = [
    "#7c2d12",
    "#7c2d12",
    "#7c2d12",
    "#7c2d12",
    "#7c2d12",
    "#ffffff",
    "#ffffff",
    "#ffffff",
    "#ffffff",
    "#ffffff",
]


def orange_colors(rank: int, max_rank: int) -> tuple[str, str, str]:
    """Return (fill, text_color, subtext_color) along the 10-stop orange ramp."""
    stop = min(
        len(ORANGE_PALETTE) - 1,
        int(rank * (len(ORANGE_PALETTE) - 1) / max(1, max_rank)),
    )
    sub_fg = "#9a3412" if stop < 5 else "#ffedd5"
    return ORANGE_PALETTE[stop], ORANGE_TEXT[stop], sub_fg


def svg_open(
    width: int,
    height: int,
    max_width: int = 740,
    margin: str = "0.9em 0",
    label: str = "",
) -> str:
    """Return the centered div and opening SVG tag with standard typography and accessibility."""
    aria = f' aria-label="{label}"' if label else ""
    return (
        f'<div style="margin: {margin}; text-align: center;">'
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img"{aria} '
        f'style="max-width: {max_width}px; height: auto; font-family: Inter, system-ui, sans-serif;" '
        f'xmlns="http://www.w3.org/2000/svg">'
    )


def arrow_marker(marker_id: str, color: str = "#1e293b", size: float = 5.2) -> str:
    """Return an SVG <marker> definition for directed arrows."""
    return (
        f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="7" refY="5" '
        f'markerWidth="{size}" markerHeight="{size}" orient="auto">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{color}" />'
        f"</marker>"
    )


def draw_grid_cell(
    x: float,
    y: float,
    cell: int,
    rank: int,
    sub_label: str,
    max_rank: int,
    *,
    sky: bool = False,
) -> list[str]:
    """Return SVG primitives for a single ranked matrix/grid cell."""
    if sky:
        bg, border, fg, sub_fg = "#e0f2fe", "#0284c7", "#0369a1", "#0284c7"
        dash = ' stroke-dasharray="4 2.5"'
    else:
        bg, fg, sub_fg = orange_colors(rank, max_rank)
        border, dash = "#ea580c", ""
    return [
        (
            f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{cell - 4}" height="{cell - 4}" '
            f'rx="6" fill="{bg}" stroke="{border}" stroke-width="1.15"{dash} />'
        ),
        (
            f'<text x="{x + cell / 2:.1f}" y="{y + cell * 0.45:.1f}" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="{fg}">{rank}</text>'
        ),
        (
            f'<text x="{x + cell / 2:.1f}" y="{y + cell * 0.76:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="{sub_fg}">'
            f"{sub_label}</text>"
        ),
    ]


def draw_step_arrow(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    marker_id: str,
    *,
    clearance: float = 18.0,
    dashed: bool = False,
    curve: float = 13.0,
    color: str | None = None,
    width: float | None = None,
) -> str:
    """Return a straight or subtly curved SVG arrow between two node centers."""
    dx, dy = x1 - x0, y1 - y0
    dist = float(np.hypot(dx, dy))
    if dist <= 1e-6:
        return ""
    ux, uy = dx / dist, dy / dist
    sx, sy = x0 + ux * clearance, y0 + uy * clearance
    ex, ey = x1 - ux * (clearance + 1.0), y1 - uy * (clearance + 1.0)
    if dashed:
        stroke = color or "#475569"
        sw = width or 1.25
        mx = (sx + ex) / 2.0 - uy * curve
        my = (sy + ey) / 2.0 + ux * curve
        return (
            f'<path d="M {sx:.1f} {sy:.1f} Q {mx:.1f} {my:.1f} {ex:.1f} {ey:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="3.5 2.5" '
            f'opacity="0.62" marker-end="url(#{marker_id})" />'
        )
    stroke = color or "#1e293b"
    sw = width or 1.75
    return (
        f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
        f'stroke="{stroke}" stroke-width="{sw}" opacity="0.85" '
        f'marker-end="url(#{marker_id})" />'
    )
