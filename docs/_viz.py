"""Contains SVG diagram generators for the combin documentation guides."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from combin import MPHF, binom, comb_to_rank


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
            f'<svg viewBox="0 0 {total_w} {total_h}" width="100%" '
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
                r_ext = int(comb_to_rank([i, j_ext], order="colex")[0])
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
            f'<svg viewBox="0 0 {width} {height}" width="100%" '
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
            f"i={i_col}: C({ci},{i_col})={bi} ≤ {rem} → c_{i_col}={ci} (r'={next_rem})</text>"
        )
        rem = next_rem

    parts.append("</svg></div>")
    return "".join(parts)


def svg_mphf_peeling(keys: list[int] | NDArray[np.uint64], mphf: MPHF) -> str:
    """Render an SVG diagram showing the acyclic 2-graph edges, vertex table g[v], and modular sum evaluation for an MPHF."""
    k_list = [int(x) for x in keys]
    n = len(k_list)
    m = mphf.table_size
    g = [int(v) for v in mphf.table]
    (a0, b0, p0, m0), (a1, b1, p1, m1) = mphf.hashes[0], mphf.hashes[1]

    edges: list[tuple[int, int, int, int]] = []
    for rank, key in enumerate(k_list):
        u = ((a0 * key + b0) % p0) % m0
        v = ((a1 * key + b1) % p1) % m1
        edges.append((rank, key, int(u), int(v)))

    col_w = 50
    pad_l = 48
    width = max(680, pad_l * 2 + m * col_w)
    height = 290
    top_y = 74
    bot_y = 212

    parts: list[str] = [
        (
            f'<div style="margin: 1.0em 0; text-align: center;">'
            f'<svg viewBox="0 0 {width} {height}" width="100%" '
            f'style="max-width: 760px; height: auto; font-family: Inter, system-ui, sans-serif;" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        (
            f'<text x="{width // 2}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">'
            f"Acyclic 2-Graph Vertex Table g[0..{m - 1}] and Key Edges (N = {n}, M = {m})</text>"
        ),
        (
            f'<text x="{width // 2}" y="40" text-anchor="middle" '
            f'font-size="11.5" fill="#64748b">'
            f"Each key s_i connects h₀(s_i) and h₁(s_i) such that (g[h₀(s_i)] + g[h₁(s_i)]) mod {n} = i</text>"
        ),
    ]

    # Compute vertex x-coordinates and key x-coordinates
    vx = [pad_l + v * col_w + col_w // 2 for v in range(m)]
    key_step = (width - 2 * pad_l) / max(1, n)
    kx = [int(pad_l + i * key_step + key_step / 2) for i in range(n)]

    stroke_palette = ["#f97316", "#0284c7", "#16a34a", "#9333ea", "#dc2626", "#ca8a04"]

    # Draw edges from each key node (bottom) to its two hash vertices (top)
    for rank, _key, u, v in edges:
        col = stroke_palette[rank % len(stroke_palette)]
        x_k = kx[rank]
        parts.append(
            f'<line x1="{x_k}" y1="{bot_y - 22}" x2="{vx[u]}" y2="{top_y + 22}" '
            f'stroke="{col}" stroke-width="1.8" opacity="0.75" />'
        )
        parts.append(
            f'<line x1="{x_k}" y1="{bot_y - 22}" x2="{vx[v]}" y2="{top_y + 22}" '
            f'stroke="{col}" stroke-width="1.8" stroke-dasharray="4,2" opacity="0.75" />'
        )

    # Draw vertex table cells g[0..M-1] along the top row
    used_verts = {u for _, _, u, _ in edges} | {v for _, _, _, v in edges}
    for v in range(m):
        cx = vx[v]
        active = v in used_verts
        bg = "#fff7ed" if active else "#f8fafc"
        border = "#ea580c" if active else "#cbd5e1"
        fg = "#9a3412" if active else "#94a3b8"
        parts.append(
            f'<rect x="{cx - 20}" y="{top_y - 18}" width="40" height="38" rx="6" '
            f'fill="{bg}" stroke="{border}" stroke-width="1.4" />'
        )
        parts.append(
            f'<text x="{cx}" y="{top_y - 3}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748b">v={v}</text>'
        )
        parts.append(
            f'<text x="{cx}" y="{top_y + 13}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700" fill="{fg}">g={g[v]}</text>'
        )

    # Draw key nodes along the bottom row showing (g[u] + g[v]) mod N = i
    for rank, key, u, v in edges:
        col = stroke_palette[rank % len(stroke_palette)]
        cx = kx[rank]
        parts.append(
            f'<rect x="{cx - 46}" y="{bot_y - 20}" width="92" height="52" rx="7" '
            f'fill="#ffffff" stroke="{col}" stroke-width="1.6" />'
        )
        parts.append(
            f'<text x="{cx}" y="{bot_y - 4}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" fill="#1e293b">'
            f"s_{rank}={key} → {rank}</text>"
        )
        parts.append(
            f'<text x="{cx}" y="{bot_y + 12}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748b">'
            f"v=({u},{v})</text>"
        )
        parts.append(
            f'<text x="{cx}" y="{bot_y + 25}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" fill="{col}">'
            f"({g[u]}+{g[v]})%{n}={rank}</text>"
        )

    parts.append("</svg></div>")
    return "".join(parts)
