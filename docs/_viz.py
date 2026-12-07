"""Contains SVG diagram generators for the combin documentation guides."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from combin import binom, comb_rank, pair_unrank
from docs._viz_apps import (
    svg_rank_sampling,
    svg_stratified_accessories,
    svg_triangle_areas,
)
from docs._viz_character import (
    svg_character,
    svg_character_grid,
    svg_character_trio,
    svg_encounter_preview,
)
from docs._viz_sets import (
    svg_dyck_paths,
    svg_partitions_young,
    svg_perm_permutohedron,
    svg_product_grid,
    svg_stars_and_bars,
    svg_subset_cube,
)
from docs._viz_spec import (
    svg_arrangements_matrix,
    svg_binom_inversion,
    svg_multiset_shift,
    svg_pruefer_peeling,
    svg_simplex_boundary_decomp,
)

__all__ = [
    "svg_arrangements_matrix",
    "svg_binom_inversion",
    "svg_character",
    "svg_character_grid",
    "svg_character_trio",
    "svg_comb_matrices",
    "svg_comb_pascal",
    "svg_dyck_paths",
    "svg_encounter_preview",
    "svg_multiset_shift",
    "svg_pairing_grid",
    "svg_partitions_young",
    "svg_perm_permutohedron",
    "svg_product_grid",
    "svg_pruefer_peeling",
    "svg_rank_sampling",
    "svg_rips_complex",
    "svg_simplex_boundary_decomp",
    "svg_simplicial_boundary",
    "svg_stars_and_bars",
    "svg_stratified_accessories",
    "svg_subset_cube",
    "svg_triangle_areas",
]


def svg_comb_matrices(
    lex_pairs: NDArray[np.int64],
    colex_pairs: NDArray[np.int64],
    n: int = 5,
) -> str:
    """Render side-by-side upper-triangular matrix traversal SVGs for lex and colex 2-combinations."""
    cell = 50
    pad_l = 44
    pad_t = 66
    panel_w = pad_l + n * cell + 24
    extra_col_w = cell + 14
    total_w = panel_w * 2 + extra_col_w + 36
    total_h = pad_t + n * cell + 54

    # Soft orange palette from light amber (rank 0) to deep burnt orange (rank 9)
    palette = [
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
    text_colors = [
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

    parts: list[str] = [
        (
            f'<div style="margin: 1.0em 0; text-align: center;">'
            f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" role="img" '
            f'aria-label="Lexicographical versus colexicographical 2-combination matrix traversals" '
            f'style="max-width: 780px; height: auto; font-family: Inter, system-ui, sans-serif;" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        "<defs>",
        (
            '<marker id="comb-arrow" viewBox="0 0 10 10" refX="7" refY="5" '
            'markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
        ),
        '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1e293b" />',
        "</marker>",
        "</defs>",
    ]

    def _draw_panel(
        ox: int,
        title: str,
        subtitle: str,
        pairs: NDArray[np.int64],
        show_ext_col: bool,
    ) -> None:
        rank_lookup: dict[tuple[int, int], int] = {
            (int(row[0]), int(row[1])): r for r, row in enumerate(pairs)
        }
        cols_to_draw = n + 1 if show_ext_col else n
        center_x = ox + pad_l + (cols_to_draw * cell) // 2

        parts.append(
            f'<text x="{center_x}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">{title}</text>'
        )
        parts.append(
            f'<text x="{center_x}" y="40" text-anchor="middle" '
            f'font-size="11.5" fill="#64748b">{subtitle}</text>'
        )

        # Row and column headers
        for idx in range(n):
            cx = ox + pad_l + idx * cell + cell // 2
            ry = pad_t + idx * cell + cell // 2
            parts.append(
                f'<text x="{cx}" y="{pad_t - 8}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">j={idx}</text>'
            )
            parts.append(
                f'<text x="{ox + pad_l - 10}" y="{ry + 4}" text-anchor="end" '
                f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">i={idx}</text>'
            )

        # Matrix cells
        for i in range(n):
            for j in range(n):
                x = ox + pad_l + j * cell
                y = pad_t + i * cell
                if i < j:
                    r = rank_lookup[(i, j)]
                    bg = palette[min(r, len(palette) - 1)]
                    fg = text_colors[min(r, len(text_colors) - 1)]
                    sub_fg = "#9a3412" if r < 5 else "#ffedd5"
                    parts.append(
                        f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" height="{cell - 4}" '
                        f'rx="6" fill="{bg}" stroke="#ea580c" stroke-width="1.2" />'
                    )
                    parts.append(
                        f'<text x="{x + cell // 2}" y="{y + 23}" text-anchor="middle" '
                        f'font-size="14" font-weight="700" fill="{fg}">{r}</text>'
                    )
                    parts.append(
                        f'<text x="{x + cell // 2}" y="{y + 39}" text-anchor="middle" '
                        f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="{sub_fg}">({i},{j})</text>'
                    )
                elif i == j:
                    parts.append(
                        f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" height="{cell - 4}" '
                        f'rx="5" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,2" />'
                    )
                    parts.append(
                        f'<text x="{x + cell // 2}" y="{y + cell // 2 + 4}" text-anchor="middle" '
                        f'font-family="JetBrains Mono, monospace" font-size="10" fill="#94a3b8">i=j</text>'
                    )
                else:
                    parts.append(
                        f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" height="{cell - 4}" '
                        f'rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.8" />'
                    )

        # Optional 6th column preview for colex showing prefix stability when n grows from 5 to 6
        if show_ext_col:
            j_ext = n
            x_ext = ox + pad_l + j_ext * cell + 8
            parts.append(
                f'<text x="{x_ext + cell // 2}" y="{pad_t - 8}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#0284c7">+j={j_ext}</text>'
            )
            for i in range(n):
                y = pad_t + i * cell
                r_ext = int(comb_rank([i, j_ext], order="colex")[0])
                parts.append(
                    f'<rect x="{x_ext + 2}" y="{y + 2}" width="{cell - 4}" height="{cell - 4}" '
                    f'rx="6" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2" stroke-dasharray="4,2" />'
                )
                parts.append(
                    f'<text x="{x_ext + cell // 2}" y="{y + 23}" text-anchor="middle" '
                    f'font-size="13" font-weight="700" fill="#0369a1">{r_ext}</text>'
                )
                parts.append(
                    f'<text x="{x_ext + cell // 2}" y="{y + 39}" text-anchor="middle" '
                    f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#0284c7">({i},{j_ext})</text>'
                )

        # Directed rank-order traversal arrows connecting r -> r + 1
        for r in range(len(pairs) - 1):
            i0, j0 = int(pairs[r, 0]), int(pairs[r, 1])
            i1, j1 = int(pairs[r + 1, 0]), int(pairs[r + 1, 1])
            x0 = ox + pad_l + j0 * cell + cell / 2
            y0 = pad_t + i0 * cell + cell / 2
            x1 = ox + pad_l + j1 * cell + cell / 2
            y1 = pad_t + i1 * cell + cell / 2
            dx, dy = x1 - x0, y1 - y0
            dist = float(np.hypot(dx, dy))
            if dist > 0:
                ux, uy = dx / dist, dy / dist
                sx, sy = x0 + ux * 16, y0 + uy * 16
                ex, ey = x1 - ux * 17, y1 - uy * 17
                # Slight curve for wrap-around jumps between rows or columns
                if abs(i1 - i0) + abs(j1 - j0) > 1:
                    mx = (sx + ex) / 2 - uy * 12
                    my = (sy + ey) / 2 + ux * 12
                    parts.append(
                        f'<path d="M {sx:.1f} {sy:.1f} Q {mx:.1f} {my:.1f} {ex:.1f} {ey:.1f}" '
                        f'fill="none" stroke="#1e293b" stroke-width="1.5" stroke-dasharray="3,2" '
                        f'opacity="0.75" marker-end="url(#comb-arrow)" />'
                    )
                else:
                    parts.append(
                        f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                        f'stroke="#1e293b" stroke-width="1.75" opacity="0.85" '
                        f'marker-end="url(#comb-arrow)" />'
                    )

    _draw_panel(
        ox=6,
        title='Lexicographical (order="lex")',
        subtitle="Scans row-by-row (matches scipy.spatial.distance.pdist)",
        pairs=lex_pairs,
        show_ext_col=False,
    )
    _draw_panel(
        ox=panel_w + 26,
        title='Colexicographical (order="colex")',
        subtitle="Scans column-by-column (appending +j=5 keeps ranks 0..9 fixed)",
        pairs=colex_pairs,
        show_ext_col=True,
    )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_comb_pascal(comb: list[int] | NDArray[np.int64], n_max: int = 8) -> str:
    """Render a Pascal's triangle & greedy combinadic decomposition diagram for a k-combination."""
    c = [int(x) for x in comb]
    k = len(c)
    terms = [int(binom(c[idx], idx + 1)) for idx in range(k)]
    total_rank = sum(terms)

    row_h = 26
    col_w = 54
    pad_l = 64
    pad_t = 52
    width = pad_l + (k + 2) * col_w + 250
    height = pad_t + (n_max + 1) * row_h + 28

    chosen = {(c[idx], idx + 1): idx for idx in range(k)}
    badge_colors = ["#f97316", "#ea580c", "#c2410c", "#9a3412"]

    parts: list[str] = [
        (
            f'<div style="margin: 1.0em 0; text-align: center;">'
            f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-label="Pascal triangle column lookup and greedy combinadic unranking for c = {tuple(c)}" '
            f'style="max-width: 720px; height: auto; font-family: Inter, system-ui, sans-serif;" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        (
            f'<text x="{pad_l + ((k + 1) * col_w) // 2}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">'
            f"Pascal Column Lookup for c = {tuple(c)}</text>"
        ),
    ]

    # Column headers m choose i
    for j in range(k + 1):
        cx = pad_l + j * col_w + col_w // 2
        label = "m \\ i" if j == 0 else f"i={j}"
        parts.append(
            f'<text x="{cx}" y="{pad_t - 10}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" fill="#64748b">{label}</text>'
        )

    for m in range(n_max + 1):
        ry = pad_t + m * row_h
        parts.append(
            f'<text x="{pad_l - 10}" y="{ry + 17}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">m={m}</text>'
        )
        for j in range(min(m + 1, k + 1)):
            val = int(binom(m, j))
            x = pad_l + j * col_w
            if (m, j) in chosen:
                idx = chosen[(m, j)]
                col = badge_colors[min(idx, len(badge_colors) - 1)]
                parts.append(
                    f'<rect x="{x + 3}" y="{ry + 2}" width="{col_w - 6}" height="{row_h - 4}" '
                    f'rx="5" fill="{col}" stroke="#7c2d12" stroke-width="1.4" />'
                )
                parts.append(
                    f'<text x="{x + col_w // 2}" y="{ry + 17}" text-anchor="middle" '
                    f'font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" fill="#ffffff">{val}</text>'
                )
            else:
                parts.append(
                    f'<rect x="{x + 3}" y="{ry + 2}" width="{col_w - 6}" height="{row_h - 4}" '
                    f'rx="4" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.9" />'
                )
                parts.append(
                    f'<text x="{x + col_w // 2}" y="{ry + 17}" text-anchor="middle" '
                    f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">{val}</text>'
                )

    # Right-hand summary card showing the combinadic sum & greedy unranking steps
    card_x = pad_l + (k + 1) * col_w + 22
    card_y = pad_t + 10
    card_w = 265
    card_h = 205
    parts.append(
        f'<rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" '
        f'rx="8" fill="#fff7ed" stroke="#fdba74" stroke-width="1.3" />'
    )
    parts.append(
        f'<text x="{card_x + 14}" y="{card_y + 24}" font-size="12.5" font-weight="700" fill="#9a3412">'
        f"Combinadic Rank Decomposition</text>"
    )

    sum_formula = " + ".join(f"C({c[idx]},{idx + 1})" for idx in range(k))
    val_formula = " + ".join(str(t) for t in terms)
    parts.append(
        f'<text x="{card_x + 14}" y="{card_y + 48}" font-family="JetBrains Mono, monospace" '
        f'font-size="11.5" fill="#7c2d12">r = {sum_formula}</text>'
    )
    parts.append(
        f'<text x="{card_x + 14}" y="{card_y + 68}" font-family="JetBrains Mono, monospace" '
        f'font-size="12" font-weight="700" fill="#ea580c">r = {val_formula} = {total_rank}</text>'
    )

    parts.append(
        f'<line x1="{card_x + 14}" y1="{card_y + 82}" x2="{card_x + card_w - 14}" y2="{card_y + 82}" '
        f'stroke="#fed7aa" stroke-width="1" />'
    )
    parts.append(
        f'<text x="{card_x + 14}" y="{card_y + 102}" font-size="12" font-weight="700" fill="#9a3412">'
        f"Greedy Unranking (r = {total_rank})</text>"
    )

    rem = total_rank
    for step, idx in enumerate(range(k - 1, -1, -1)):
        i_col = idx + 1
        ci = c[idx]
        bi = terms[idx]
        next_rem = rem - bi
        y_pos = card_y + 124 + step * 24
        parts.append(
            f'<text x="{card_x + 14}" y="{y_pos}" font-family="JetBrains Mono, monospace" '
            f'font-size="11" fill="#7c2d12">'
            f"i={i_col}: C({ci},{i_col})={bi} ≤ {rem} → c_{idx}={ci} (r'={next_rem})</text>"
        )
        rem = next_rem

    parts.append("</svg></div>")
    return "".join(parts)


def svg_rips_complex(
    points: NDArray[np.floating[Any]],
    radius: float,
    edges: NDArray[np.int64],
    triangles: NDArray[np.int64],
) -> str:
    """Render a Vietoris-Rips 2-complex with epsilon-balls, active edges, and translucent 2-simplices."""
    pts = np.asarray(points, dtype=np.float64)
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)

    scale = 120.0
    r_px = radius * scale
    pad_x = r_px + 18.0
    pad_t = 48.0 + r_px + 8.0
    pad_b = r_px + 34.0
    w = round((xmax - xmin) * scale + 2.0 * pad_x)
    h = round((ymax - ymin) * scale + pad_t + pad_b)

    def _xy(idx: int) -> tuple[float, float]:
        px = pad_x + (float(pts[idx, 0]) - float(xmin)) * scale
        py = pad_t + (float(ymax) - float(pts[idx, 1])) * scale
        return px, py

    coords = [_xy(i) for i in range(len(pts))]
    edge_ranks = (
        comb_rank(edges, order="colex")
        if len(edges) > 0
        else np.array([], dtype=np.uint64)
    )
    tri_ranks = (
        comb_rank(triangles, order="colex")
        if len(triangles) > 0
        else np.array([], dtype=np.uint64)
    )

    parts: list[str] = [
        (
            f'<div style="margin: 1.0em 0; text-align: center;">'
            f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
            f'aria-label="Vietoris-Rips 2-complex at radius {radius:.2f} with {len(edges)} edges and {len(triangles)} triangles" '
            f'style="max-width: 760px; height: auto; font-family: Inter, system-ui, sans-serif;" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        (
            "<style>"
            ".rips-ball{fill:#f97316;fill-opacity:0.08;stroke:#ea580c;stroke-opacity:0.32;"
            "stroke-width:1.1;stroke-dasharray:4 3;transition:all 0.16s ease;}"
            ".rips-node:hover .rips-ball{fill-opacity:0.22;stroke-opacity:0.95;"
            "stroke-dasharray:none;stroke-width:1.8;}"
            ".rips-node:hover .rips-dot{fill:#fff7ed;stroke-width:2.4;}"
            ".rips-tri{fill:#f97316;fill-opacity:0.24;stroke:none;transition:fill-opacity 0.16s ease;}"
            ".rips-tri:hover{fill-opacity:0.46;}"
            ".rips-edge{stroke:#9a3412;stroke-width:2.1;stroke-linecap:round;opacity:0.88;"
            "transition:stroke-width 0.16s ease,stroke 0.16s ease;}"
            ".rips-edge:hover{stroke:#ea580c;stroke-width:3.2;}"
            "</style>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"Vietoris–Rips 2-Complex VR_ε(X)  (ε = {radius:.2f}, threshold 2ε = {2 * radius:.2f})</text>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11.5" fill="#64748b">'
            f"Hover any vertex to highlight its ε-ball or any 2-simplex to inspect its colex rank</text>"
        ),
    ]

    # 1. Filled 2-simplices (triangles) with translucent orange opacity
    for idx, tri in enumerate(triangles):
        u, v, t = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = coords[u], coords[v], coords[t]
        pts_str = (
            f"{p0[0]:.1f},{p0[1]:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
        )
        rk = int(tri_ranks[idx])
        parts.append(
            f'<polygon class="rips-tri" points="{pts_str}">'
            f"<title>2-simplex [{u}, {v}, {t}] (colex rank {rk})</title></polygon>"
        )

    # 3. Active 1-simplices (edges)
    for idx, edge in enumerate(edges):
        u, v = int(edge[0]), int(edge[1])
        (x0, y0), (x1, y1) = coords[u], coords[v]
        rk = int(edge_ranks[idx])
        parts.append(
            f'<line class="rips-edge" x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}">'
            f"<title>1-simplex [{u}, {v}] (colex rank {rk})</title></line>"
        )

    # 4. Vertices + hover-active ε-balls
    for i, (cx, cy) in enumerate(coords):
        parts.append('<g class="rips-node" style="cursor:pointer;">')
        parts.append(
            f'<circle class="rips-ball" cx="{cx:.1f}" cy="{cy:.1f}" r="{r_px:.1f}" '
            f'pointer-events="none" />'
        )
        parts.append(
            f'<circle class="rips-dot" cx="{cx:.1f}" cy="{cy:.1f}" r="11" '
            f'fill="#ffffff" stroke="#ea580c" stroke-width="1.8" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" '
            f'font-weight="700" fill="#7c2d12">{i}</text>'
        )
        parts.append(
            f"<title>0-simplex [{i}] (ball radius ε = {radius:.2f})</title></g>"
        )

    # 5. Compact bottom legend + 2ε scale bar
    ly = h - 16
    bar_x = 24.0
    bar_len = 2.0 * r_px
    parts.append(
        f'<line x1="{bar_x:.1f}" y1="{ly}" x2="{bar_x + bar_len:.1f}" y2="{ly}" '
        f'stroke="#64748b" stroke-width="1.6" />'
    )
    parts.append(
        f'<line x1="{bar_x:.1f}" y1="{ly - 4}" x2="{bar_x:.1f}" y2="{ly + 4}" '
        f'stroke="#64748b" stroke-width="1.6" />'
    )
    parts.append(
        f'<line x1="{bar_x + bar_len:.1f}" y1="{ly - 4}" x2="{bar_x + bar_len:.1f}" y2="{ly + 4}" '
        f'stroke="#64748b" stroke-width="1.6" />'
    )
    parts.append(
        f'<text x="{bar_x + bar_len + 8:.1f}" y="{ly + 4}" '
        f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">'
        f"2ε = {2 * radius:.2f}</text>"
    )

    lx = w - 310
    parts.append(
        f'<circle cx="{lx}" cy="{ly}" r="6" fill="#fff7ed" stroke="#ea580c" '
        f'stroke-width="1.2" stroke-dasharray="2.5 2" />'
    )
    parts.append(
        f'<text x="{lx + 11}" y="{ly + 4}" font-size="11" fill="#64748b">ε-ball</text>'
    )
    parts.append(
        f'<line x1="{lx + 62}" y1="{ly}" x2="{lx + 84}" y2="{ly}" '
        f'stroke="#9a3412" stroke-width="2.1" />'
    )
    parts.append(
        f'<text x="{lx + 90}" y="{ly + 4}" font-size="11" fill="#64748b">'
        f"1-simplex ({len(edges)})</text>"
    )
    parts.append(
        f'<polygon points="{lx + 186},{ly + 6} {lx + 194},{ly - 6} {lx + 202},{ly + 6}" '
        f'fill="#f97316" fill-opacity="0.32" stroke="#ea580c" stroke-width="1" />'
    )
    parts.append(
        f'<text x="{lx + 208}" y="{ly + 4}" font-size="11" fill="#64748b">'
        f"2-simplex ({len(triangles)})</text>"
    )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_simplicial_boundary(
    points: NDArray[np.floating[Any]],
    edges: NDArray[np.int64],
    triangles: NDArray[np.int64],
    d1: Any,
    d2: Any,
) -> str:
    """Render an oriented simplicial complex beside its oriented boundary matrices D1 and D2."""
    pts = np.asarray(points, dtype=np.float64)
    d1_dense = d1.toarray()
    d2_dense = d2.toarray()
    n_verts, n_edges = d1_dense.shape
    n_tris = d2_dense.shape[1]

    cell = 28
    left_w = 292
    d1_x = left_w + 38
    d1_w = n_edges * cell
    d2_x = d1_x + d1_w + 62
    d2_w = n_tris * cell
    total_w = d2_x + d2_w + 24
    mat_top = 86
    total_h = max(290, mat_top + max(n_verts, n_edges) * cell + 34)

    # Map point coordinates into the left complex panel
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    span_x = max(float(xmax - xmin), 1e-6)
    span_y = max(float(ymax - ymin), 1e-6)
    usable_w, usable_h = left_w - 58.0, total_h - 118.0
    scale = min(usable_w / span_x, usable_h / span_y)
    ox = 29.0 + (usable_w - span_x * scale) / 2.0
    oy = 74.0 + (usable_h - span_y * scale) / 2.0
    coords = [
        (
            ox + (float(pts[i, 0]) - float(xmin)) * scale,
            oy + (float(ymax) - float(pts[i, 1])) * scale,
        )
        for i in range(n_verts)
    ]

    parts: list[str] = [
        (
            f'<div style="margin: 1.0em 0; text-align: center;">'
            f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" role="img" '
            f'aria-label="Oriented simplicial complex beside its sparse boundary matrices D1 and D2" '
            f'style="max-width: 780px; height: auto; font-family: Inter, system-ui, sans-serif;" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        "<defs>",
        (
            '<marker id="bnd-arrow" viewBox="0 0 10 10" refX="7" refY="5" '
            'markerWidth="5.5" markerHeight="5.5" orient="auto">'
            '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#9a3412" />'
            "</marker>"
        ),
        (
            '<marker id="tri-orient" viewBox="0 0 10 10" refX="6" refY="5" '
            'markerWidth="4.8" markerHeight="4.8" orient="auto">'
            '<path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#c2410c" />'
            "</marker>"
        ),
        "</defs>",
        (
            f'<text x="{left_w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">Oriented Complex K</text>'
        ),
        (
            f'<text x="{left_w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">Edges u → v (u &lt; v) &amp; 2-simplices</text>'
        ),
    ]

    # Filled oriented triangles with centroid orientation arc
    for t_idx, tri in enumerate(triangles):
        u, v, w = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = coords[u], coords[v], coords[w]
        pts_str = (
            f"{p0[0]:.1f},{p0[1]:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
        )
        cx = (p0[0] + p1[0] + p2[0]) / 3.0
        cy = (p0[1] + p1[1] + p2[1]) / 3.0
        parts.append(
            f'<polygon points="{pts_str}" fill="#f97316" fill-opacity="0.20" stroke="none" />'
        )
        cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        sweep = 1 if cross > 0 else 0
        arc_d = (
            f"M {cx + 9:.1f} {cy - 4:.1f} A 10 10 0 1 {sweep} {cx + 8:.1f} {cy + 6:.1f}"
            if sweep == 0
            else f"M {cx + 8:.1f} {cy + 6:.1f} A 10 10 0 1 1 {cx + 9:.1f} {cy - 4:.1f}"
        )
        parts.append(
            f'<path d="{arc_d}" '
            f'fill="none" stroke="#c2410c" stroke-width="1.35" marker-end="url(#tri-orient)" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 3.5:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9" '
            f'font-weight="700" fill="#9a3412">t{t_idx}</text>'
        )

    # Directed edges with midpoint arrow and outward-facing labels
    tri_centers = [
        (
            (coords[int(t[0])][0] + coords[int(t[1])][0] + coords[int(t[2])][0]) / 3.0,
            (coords[int(t[0])][1] + coords[int(t[1])][1] + coords[int(t[2])][1]) / 3.0,
        )
        for t in triangles
    ]
    for e_idx, edge in enumerate(edges):
        u, v = int(edge[0]), int(edge[1])
        (x0, y0), (x1, y1) = coords[u], coords[v]
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        dx, dy = x1 - x0, y1 - y0
        dist = float(np.hypot(dx, dy))
        ux, uy = (dx / dist, dy / dist) if dist > 0 else (0.0, 0.0)
        parts.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="#9a3412" stroke-width="1.9" />'
        )
        parts.append(
            f'<line x1="{mx - ux * 5:.1f}" y1="{my - uy * 5:.1f}" '
            f'x2="{mx + ux * 5:.1f}" y2="{my + uy * 5:.1f}" '
            f'stroke="#9a3412" stroke-width="1.9" marker-end="url(#bnd-arrow)" />'
        )
        # Pick the perpendicular side farthest from all triangle centroids
        nx, ny = -uy, ux
        cand_a = (mx + nx * 13.0, my + ny * 13.0)
        cand_b = (mx - nx * 13.0, my - ny * 13.0)
        if tri_centers:
            da = min(np.hypot(cand_a[0] - tx, cand_a[1] - ty) for tx, ty in tri_centers)
            db = min(np.hypot(cand_b[0] - tx, cand_b[1] - ty) for tx, ty in tri_centers)
            if abs(da - db) < 4.0:
                lx_e, ly_e = mx + nx * 11.0, my - 26.0
            else:
                lx_e, ly_e = cand_a if da >= db else cand_b
        else:
            lx_e, ly_e = cand_a
        parts.append(
            f'<text x="{lx_e:.1f}" y="{ly_e + 3:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9" fill="#64748b">e{e_idx}</text>'
        )

    # Vertices
    for i, (cx, cy) in enumerate(coords):
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="#ffffff" '
            f'stroke="#ea580c" stroke-width="1.8" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" '
            f'font-weight="700" fill="#7c2d12">{i}</text>'
        )

    def _draw_matrix(
        ox_m: int,
        title: str,
        subtitle: str,
        mat: NDArray[Any],
        row_labels: list[str],
        col_labels: list[str],
    ) -> None:
        _nrows, ncols = mat.shape
        cx_m = ox_m + (ncols * cell) / 2.0
        parts.append(
            f'<text x="{cx_m:.1f}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">{title}</text>'
        )
        parts.append(
            f'<text x="{cx_m:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">{subtitle}</text>'
        )
        for j, clab in enumerate(col_labels):
            x = ox_m + j * cell + cell / 2.0
            parts.append(
                f'<text x="{x:.1f}" y="{mat_top - 8}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="9.5" '
                f'font-weight="600" fill="#64748b">{clab}</text>'
            )
        for i, rlab in enumerate(row_labels):
            y = mat_top + i * cell + cell / 2.0 + 3.5
            parts.append(
                f'<text x="{ox_m - 7}" y="{y:.1f}" text-anchor="end" '
                f'font-family="JetBrains Mono, monospace" font-size="9.5" '
                f'fill="#64748b">{rlab}</text>'
            )
            for j in range(ncols):
                val = int(mat[i, j])
                rx = ox_m + j * cell + 2
                ry = mat_top + i * cell + 2
                if val > 0:
                    bg, border, fg, txt = "#e0f2fe", "#0284c7", "#0369a1", "+1"
                elif val < 0:
                    bg, border, fg, txt = "#ffedd5", "#ea580c", "#c2410c", "-1"
                else:
                    bg, border, fg, txt = "#f8fafc", "#e2e8f0", "#cbd5e1", "·"
                parts.append(
                    f'<rect x="{rx}" y="{ry}" width="{cell - 4}" height="{cell - 4}" '
                    f'rx="4" fill="{bg}" stroke="{border}" stroke-width="1" />'
                )
                parts.append(
                    f'<text x="{rx + (cell - 4) / 2:.1f}" y="{ry + (cell - 4) / 2 + 4:.1f}" '
                    f'text-anchor="middle" font-family="JetBrains Mono, monospace" '
                    f'font-size="10.5" font-weight="700" fill="{fg}">{txt}</text>'
                )

    v_labels = [f"{i}" for i in range(n_verts)]
    e_labels = [f"e{i}" for i in range(n_edges)]
    t_labels = [f"t{i}" for i in range(n_tris)]
    _draw_matrix(
        d1_x, "D₁ (∂₁ : C₁ → C₀)", f"{n_verts}×{n_edges}", d1_dense, v_labels, e_labels
    )
    _draw_matrix(
        d2_x, "D₂ (∂₂ : C₂ → C₁)", f"{n_edges}×{n_tris}", d2_dense, e_labels, t_labels
    )

    # Bottom verification badge
    parts.append(
        f'<text x="{(d1_x + d2_x + d2_w) / 2:.1f}" y="{total_h - 10}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">'
        f"D₁ @ D₂ = 0   (+1 sky, -1 orange, 0 muted)</text>"
    )
    parts.append("</svg></div>")
    return "".join(parts)


def svg_pairing_grid(method: str, grid: NDArray[np.uint64]) -> str:
    """Render an n x n pairing-function traversal grid with rank-order arrows and boundary extensions."""
    g = np.asarray(grid, dtype=np.uint64)
    n = int(g.shape[0])
    cell = 54
    pad_l = 48
    pad_t = 68
    pad_r = 44
    pad_b = 46
    total_w = pad_l + n * cell + pad_r
    total_h = pad_t + n * cell + pad_b

    meta = {
        "cantor": (
            "Cantor Diagonal Pairing",
            "SW diagonals x + y = s (packed prefix 0..20)",
        ),
        "szudzik": (
            "Szudzik Square-Shell Pairing",
            "Square shells m = max(x, y) (100% packed 0..35)",
        ),
        "rosenberg_strong": (
            "Rosenberg–Strong Shell Pairing",
            "Continuous L-shells m = max(x, y) (100% packed 0..35)",
        ),
        "morton": (
            "2D Morton Code (Z-Order Curve)",
            "Quadtree Z-curve (4×4 block 0..15 packed)",
        ),
    }
    title, subtitle = meta[method]

    palette = [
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
    text_colors = [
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

    # Determine which cells belong to the largest fully packed contiguous prefix 0..P-1
    if method == "cantor":
        packed_max = n * (n + 1) // 2 - 1
    elif method == "morton":
        pow2 = 1 << (n.bit_length() - 1)
        packed_max = pow2 * pow2 - 1
    else:
        packed_max = n * n - 1

    def _center(x: int, y: int) -> tuple[float, float]:
        return pad_l + x * cell + cell / 2.0, pad_t + y * cell + cell / 2.0

    # Build rank -> (x, y) lookup for all visible cells
    rank_pos: dict[int, tuple[int, int]] = {}
    for y in range(n):
        for x in range(n):
            rank_pos[int(g[y, x])] = (x, y)

    grid_cx = pad_l + (n * cell) / 2.0
    marker_id = f"pair-arrow-{method}"
    stub_id = f"pair-stub-{method}"
    parts: list[str] = [
        (
            f'<div style="margin: 0.8em 0; text-align: center;">'
            f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" role="img" '
            f'aria-label="{title} traversal on a {n} by {n} lattice" '
            f'style="max-width: 460px; height: auto; font-family: Inter, system-ui, sans-serif;" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        "<defs>",
        (
            f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="7" refY="5" '
            f'markerWidth="5.2" markerHeight="5.2" orient="auto">'
            f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1e293b" />'
            f"</marker>"
        ),
        (
            f'<marker id="{stub_id}" viewBox="0 0 10 10" refX="7" refY="5" '
            f'markerWidth="5.0" markerHeight="5.0" orient="auto">'
            f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0284c7" />'
            f"</marker>"
        ),
        "</defs>",
        (
            f'<text x="{grid_cx:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">{title}</text>'
        ),
        (
            f'<text x="{grid_cx:.1f}" y="40" text-anchor="middle" '
            f'font-size="10.5" fill="#64748b">{subtitle}</text>'
        ),
    ]

    # Axis headers (x across columns, y down rows)
    for idx in range(n):
        cx, _ = _center(idx, 0)
        _, cy = _center(0, idx)
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t - 9}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">x={idx}</text>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">y={idx}</text>'
        )

    # Grid cells
    for y in range(n):
        for x in range(n):
            r = int(g[y, x])
            px = pad_l + x * cell
            py = pad_t + y * cell
            if r <= packed_max:
                stop = min(
                    len(palette) - 1,
                    int(r * (len(palette) - 1) / max(1, packed_max)),
                )
                bg = palette[stop]
                fg = text_colors[stop]
                sub_fg = "#9a3412" if stop < 5 else "#ffedd5"
                parts.append(
                    f'<rect x="{px + 2}" y="{py + 2}" width="{cell - 4}" height="{cell - 4}" '
                    f'rx="6" fill="{bg}" stroke="#ea580c" stroke-width="1.15" />'
                )
            else:
                fg = "#0369a1"
                sub_fg = "#0284c7"
                parts.append(
                    f'<rect x="{px + 2}" y="{py + 2}" width="{cell - 4}" height="{cell - 4}" '
                    f'rx="6" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.1" '
                    f'stroke-dasharray="4 2.5" />'
                )
            parts.append(
                f'<text x="{px + cell / 2:.1f}" y="{py + 24}" text-anchor="middle" '
                f'font-size="13.5" font-weight="700" fill="{fg}">{r}</text>'
            )
            parts.append(
                f'<text x="{px + cell / 2:.1f}" y="{py + 41}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="{sub_fg}">'
                f"({x},{y})</text>"
            )

    # Directed rank-order traversal arrows r -> r + 1 between visible cells
    for r in sorted(rank_pos):
        if r + 1 not in rank_pos:
            continue
        (x0, y0), (x1, y1) = rank_pos[r], rank_pos[r + 1]
        cx0, cy0 = _center(x0, y0)
        cx1, cy1 = _center(x1, y1)
        dx, dy = cx1 - cx0, cy1 - cy0
        dist = float(np.hypot(dx, dy))
        if dist == 0:
            continue
        ux, uy = dx / dist, dy / dist
        sx, sy = cx0 + ux * 18.0, cy0 + uy * 18.0
        ex, ey = cx1 - ux * 19.0, cy1 - uy * 19.0
        cheb = max(abs(x1 - x0), abs(y1 - y0))
        if cheb == 1:
            parts.append(
                f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                f'stroke="#1e293b" stroke-width="1.7" opacity="0.82" '
                f'marker-end="url(#{marker_id})" />'
            )
        else:
            curve = 14.0 if r <= packed_max else 10.0
            mx = (sx + ex) / 2.0 - uy * curve
            my = (sy + ey) / 2.0 + ux * curve
            parts.append(
                f'<path d="M {sx:.1f} {sy:.1f} Q {mx:.1f} {my:.1f} {ex:.1f} {ey:.1f}" '
                f'fill="none" stroke="#475569" stroke-width="1.25" stroke-dasharray="3.5 2.5" '
                f'opacity="0.58" marker-end="url(#{marker_id})" />'
            )

    # Outgoing boundary arrows showing how the pairing extends into N^2
    for r in sorted(rank_pos):
        if r + 1 in rank_pos:
            continue
        x0, y0 = rank_pos[r]
        nxt = pair_unrank(r + 1, method=method)
        x1, y1 = int(nxt[0]), int(nxt[1])
        is_adjacent_exit = max(abs(x1 - x0), abs(y1 - y0)) == 1
        is_final_packed = r == packed_max and method in ("szudzik", "rosenberg_strong")
        if is_adjacent_exit:
            cx0, cy0 = _center(x0, y0)
            dx, dy = float(x1 - x0), float(y1 - y0)
            dist = float(np.hypot(dx, dy))
            ux, uy = dx / dist, dy / dist
            sx, sy = cx0 + ux * 20.0, cy0 + uy * 20.0
            ex, ey = sx + ux * 18.0, sy + uy * 18.0
            parts.append(
                f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                f'stroke="#0284c7" stroke-width="1.5" stroke-dasharray="3 2" '
                f'marker-end="url(#{stub_id})" />'
            )
        elif is_final_packed:
            cx0, cy0 = _center(x0, y0)
            ex, ey = cx0 + 28.0, cy0 + 22.0
            parts.append(
                f'<path d="M {cx0 + 18:.1f} {cy0 + 12:.1f} Q {cx0 + 26:.1f} {cy0 + 14:.1f} '
                f'{ex:.1f} {ey:.1f}" fill="none" stroke="#0284c7" stroke-width="1.5" '
                f'stroke-dasharray="3 2" marker-end="url(#{stub_id})" />'
            )

    # Compact footer note showing the first rank that leaves [0, n)^2
    first_off = next(r for r in range(n * n + 1) if r not in rank_pos)
    off_xy = tuple(int(v) for v in pair_unrank(first_off, method=method))
    footer = f"First off-grid rank: {first_off} → {off_xy}"
    parts.append(
        f'<text x="{grid_cx:.1f}" y="{total_h - 10}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">'
        f"{footer}</text>"
    )
    parts.append("</svg></div>")
    return "".join(parts)
