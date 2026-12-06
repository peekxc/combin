"""SVG diagram generators for Indexed Family documentation guides (docs/sets/)."""

from __future__ import annotations

import numpy as np

from combin import bal_seqs, comps, nparts, perms, products, subsets
from docs._viz_base import (
    arrow_marker,
    draw_grid_cell,
    draw_step_arrow,
    orange_colors,
    svg_open,
)


def svg_product_grid(order: str = "lex", dims: tuple[int, int] = (3, 4)) -> str:
    """Render an n0 x n1 mixed-radix Cartesian product traversal grid."""
    rows_n, cols_n = dims
    tuples = products(list(dims), order=order)
    total = len(tuples)

    cell = 56
    pad_l, pad_t, pad_r, pad_b = 56, 66, 26, 26
    w = pad_l + cols_n * cell + pad_r
    h = pad_t + rows_n * cell + pad_b
    cx_mid = pad_l + (cols_n * cell) / 2.0

    meta = {
        "lex": (
            "Lexicographical Order",
            "Row-major: rightmost digit x₁ varies fastest",
        ),
        "colex": (
            "Colexicographical Order",
            "Column-major: leftmost digit x₀ varies fastest",
        ),
        "gray": (
            "Reflected Mixed-Radix Gray",
            "Every step changes one digit by ±1 (L₁ = 1)",
        ),
    }
    title, subtitle = meta[order]
    mid = f"prod-arr-{order}"

    parts = [
        svg_open(w, h, max_width=400, label=f"{title} on {rows_n} by {cols_n} grid"),
        f"<defs>{arrow_marker(mid)}</defs>",
        (
            f'<text x="{cx_mid:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">{title}</text>'
        ),
        (
            f'<text x="{cx_mid:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">{subtitle}</text>'
        ),
    ]

    for c in range(cols_n):
        parts.append(
            f'<text x="{pad_l + c * cell + cell / 2:.1f}" y="{pad_t - 9}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">x₁={c}</text>'
        )
    for r in range(rows_n):
        parts.append(
            f'<text x="{pad_l - 10}" y="{pad_t + r * cell + cell / 2 + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="11" fill="#64748b">x₀={r}</text>'
        )

    pos: dict[int, tuple[float, float]] = {}
    for rank, row in enumerate(tuples):
        x0, x1 = int(row[0]), int(row[1])
        px, py = pad_l + x1 * cell, pad_t + x0 * cell
        pos[rank] = (px + cell / 2.0, py + cell / 2.0)
        parts.extend(draw_grid_cell(px, py, cell, rank, f"({x0},{x1})", total - 1))

    for rank in range(total - 1):
        r0, c0 = int(tuples[rank, 0]), int(tuples[rank, 1])
        r1, c1 = int(tuples[rank + 1, 0]), int(tuples[rank + 1, 1])
        l1 = abs(r1 - r0) + abs(c1 - c0)
        x0, y0 = pos[rank]
        x1, y1 = pos[rank + 1]
        parts.append(
            draw_step_arrow(x0, y0, x1, y1, mid, clearance=18.5, dashed=(l1 > 1))
        )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_subset_cube(order: str = "gray") -> str:
    """Render the Boolean 3-cube Hasse lattice with directed rank-order traversal arrows."""
    mats = subsets(3, order=order)
    w, h = 520, 316

    meta = {
        "lex": ("Lexicographical Order", "Binary counting order on {0, 1}³"),
        "colex": (
            "Colexicographical Order",
            "Least-significant coordinate varies fastest",
        ),
        "gray": (
            "Binary Reflected Gray Order",
            "Hamiltonian cycle along cube edges (d_H = 1)",
        ),
        "size": ("Cardinality (Size) Order", "Sweeps layer by layer k = 0 → 1 → 2 → 3"),
    }
    title, subtitle = meta[order]
    m_solid = f"sub-solid-{order}"
    m_dash = f"sub-dash-{order}"

    # Hasse lattice coordinates grouped by subset size k = 0, 1, 2, 3 (bottom to top)
    node_xy: dict[tuple[int, int, int], tuple[float, float]] = {
        (0, 0, 0): (260.0, 274.0),
        (1, 0, 0): (120.0, 206.0),
        (0, 1, 0): (260.0, 206.0),
        (0, 0, 1): (400.0, 206.0),
        (1, 1, 0): (120.0, 134.0),
        (1, 0, 1): (260.0, 134.0),
        (0, 1, 1): (400.0, 134.0),
        (1, 1, 1): (260.0, 68.0),
    }
    elems = ("a", "b", "c")

    parts = [
        svg_open(w, h, max_width=520, label=f"{title} traversal of the Boolean 3-cube"),
        f"<defs>{arrow_marker(m_solid, '#ea580c', 5.5)}{arrow_marker(m_dash, '#64748b', 5.0)}</defs>",
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">{title}</text>'
        ),
        (
            f'<text x="{w / 2:.1f}" y="39" text-anchor="middle" '
            f'font-size="11" fill="#64748b">{subtitle}</text>'
        ),
    ]

    # Layer labels on left
    for k, ly in [(0, 278), (1, 210), (2, 138), (3, 72)]:
        parts.append(
            f'<text x="26" y="{ly}" font-family="JetBrains Mono, monospace" '
            f'font-size="10.5" fill="#94a3b8">k={k}</text>'
        )

    # Underlying Q_3 Hasse edges (Hamming distance 1)
    keys = list(node_xy)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            if sum(x != y for x, y in zip(a, b)) == 1:
                x0, y0 = node_xy[a]
                x1, y1 = node_xy[b]
                parts.append(
                    f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                    f'stroke="#cbd5e1" stroke-width="1.2" opacity="0.65" />'
                )

    # Traversal arrows r -> r + 1
    seq = [tuple(int(v) for v in row) for row in mats]
    for r in range(len(seq) - 1):
        a, b = seq[r], seq[r + 1]
        dh = sum(x != y for x, y in zip(a, b))
        x0, y0 = node_xy[a]
        x1, y1 = node_xy[b]
        if dh == 1:
            parts.append(
                draw_step_arrow(
                    x0,
                    y0,
                    x1,
                    y1,
                    m_solid,
                    clearance=24.0,
                    dashed=False,
                    color="#ea580c",
                    width=2.1,
                )
            )
        else:
            parts.append(
                draw_step_arrow(
                    x0,
                    y0,
                    x1,
                    y1,
                    m_dash,
                    clearance=24.0,
                    dashed=True,
                    curve=18.0,
                    color="#64748b",
                    width=1.35,
                )
            )

    # Subset nodes
    for rank, bits in enumerate(seq):
        cx, cy = node_xy[bits]
        bg, fg, sub_fg = orange_colors(rank, len(seq) - 1)
        bit_str = "".join(str(b) for b in bits)
        chosen = "{" + ",".join(elems[i] for i, b in enumerate(bits) if b) + "}"
        parts.append("<g>")
        parts.append(
            f'<rect x="{cx - 32:.1f}" y="{cy - 19:.1f}" width="64" height="38" rx="8" '
            f'fill="{bg}" stroke="#ea580c" stroke-width="1.35" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy - 2:.1f}" text-anchor="middle" '
            f'font-size="12.5" font-weight="700" fill="{fg}">r={rank}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 12:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="{sub_fg}">'
            f"{bit_str}</text>"
        )
        parts.append(f"<title>rank {rank}: {bit_str} → {chosen}</title></g>")

    parts.append("</svg></div>")
    return "".join(parts)


def svg_perm_permutohedron(order: str = "gray") -> str:
    """Render the hexagonal S_3 permutohedron showing lex vs. SJT Gray rank traversal."""
    all_p = perms(3, order=order)
    w, h = 480, 310
    cx, cy, rad = 240.0, 174.0, 96.0

    meta = {
        "lex": (
            "Lexicographical (Lehmer Code)",
            "Chord jumps across the S₃ permutohedron",
        ),
        "gray": (
            "Steinhaus–Johnson–Trotter Gray",
            "Walks the hexagon perimeter (1 adjacent swap)",
        ),
    }
    title, subtitle = meta[order]
    m_solid = f"perm-solid-{order}"
    m_dash = f"perm-dash-{order}"

    # Hexagon vertices in adjacent-transposition cycle order (clockwise from top-left)
    cycle = [
        (0, 1, 2),
        (0, 2, 1),
        (2, 0, 1),
        (2, 1, 0),
        (1, 2, 0),
        (1, 0, 2),
    ]
    angles = np.linspace(-2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0, 6, endpoint=False)
    node_xy = {
        p: (cx + rad * float(np.cos(a)), cy + rad * float(np.sin(a)))
        for p, a in zip(cycle, angles)
    }

    def _is_adj_swap(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        diffs = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diffs) == 2 and diffs[1] == diffs[0] + 1

    def _lehmer(p: tuple[int, ...]) -> str:
        code = [
            sum(1 for j in range(i + 1, len(p)) if p[j] < p[i]) for i in range(len(p))
        ]
        return "".join(str(x) for x in code)

    parts = [
        svg_open(
            w, h, max_width=480, label=f"{title} traversal on the S3 permutohedron"
        ),
        f"<defs>{arrow_marker(m_solid, '#ea580c', 5.6)}{arrow_marker(m_dash, '#64748b', 5.0)}</defs>",
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">{title}</text>'
        ),
        (
            f'<text x="{w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">{subtitle}</text>'
        ),
    ]

    # Underlying hexagon edges (adjacent transpositions)
    for i in range(6):
        x0, y0 = node_xy[cycle[i]]
        x1, y1 = node_xy[cycle[(i + 1) % 6]]
        parts.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="#cbd5e1" stroke-width="1.5" />'
        )

    seq = [tuple(int(v) for v in row) for row in all_p]
    for r in range(len(seq) - 1):
        a, b = seq[r], seq[r + 1]
        x0, y0 = node_xy[a]
        x1, y1 = node_xy[b]
        if _is_adj_swap(a, b):
            parts.append(
                draw_step_arrow(
                    x0,
                    y0,
                    x1,
                    y1,
                    m_solid,
                    clearance=34.0,
                    dashed=False,
                    color="#ea580c",
                    width=2.2,
                )
            )
        else:
            parts.append(
                draw_step_arrow(
                    x0,
                    y0,
                    x1,
                    y1,
                    m_dash,
                    clearance=34.0,
                    dashed=True,
                    curve=14.0,
                    color="#64748b",
                    width=1.45,
                )
            )

    # Vertex cards
    for rank, p in enumerate(seq):
        vx, vy = node_xy[p]
        bg, fg, sub_fg = orange_colors(rank, len(seq) - 1)
        p_str = "(" + ",".join(str(x) for x in p) + ")"
        parts.append("<g>")
        parts.append(
            f'<rect x="{vx - 40:.1f}" y="{vy - 21:.1f}" width="80" height="42" rx="8" '
            f'fill="{bg}" stroke="#ea580c" stroke-width="1.4" />'
        )
        parts.append(
            f'<text x="{vx:.1f}" y="{vy - 3:.1f}" text-anchor="middle" '
            f'font-size="12.5" font-weight="700" fill="{fg}">r={rank} {p_str}</text>'
        )
        parts.append(
            f'<text x="{vx:.1f}" y="{vy + 13:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="{sub_fg}">'
            f"L={_lehmer(p)}</text>"
        )
        parts.append(
            f"<title>rank {rank}: {p_str}, Lehmer code {_lehmer(p)}</title></g>"
        )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_partitions_young(n: int = 8, k: int = 3) -> str:
    """Render all RSF partitions of n into k parts as Young diagrams showing the DP split."""
    parts_arr = nparts(n, k)
    total = len(parts_arr)
    sq = 18
    card_w = 128
    gap = 12
    pad_x = 18
    w = pad_x * 2 + total * card_w + max(0, total - 1) * gap
    h = 208

    count_a1 = sum(1 for row in parts_arr if int(row[0]) == 1)
    count_ge2 = total - count_a1

    svg: list[str] = [
        svg_open(
            w,
            h,
            max_width=740,
            label=f"Young diagrams for P({n}, {k}) showing the DP split",
        ),
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"Restricted Partitions P({n}, {k}) = P({n - 1}, {k - 1}) + P({n - k}, {k}) "
            f"= {count_a1} + {count_ge2} = {total}</text>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">'
            f"Sky box: a₀ = 1 removed → P({n - 1},{k - 1})   |   "
            f"Deep-orange column: −1 per part → P({n - k},{k})</text>"
        ),
    ]

    for idx, row in enumerate(parts_arr):
        vals = [int(v) for v in row]
        cx = pad_x + idx * (card_w + gap)
        is_a1 = vals[0] == 1
        card_border = "#0284c7" if is_a1 else "#ea580c"
        svg.append(
            f'<rect x="{cx}" y="54" width="{card_w}" height="114" rx="8" '
            f'fill="#f8fafc" stroke="{card_border}" stroke-width="1.2" />'
        )
        svg.append(
            f'<text x="{cx + card_w / 2:.1f}" y="72" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" '
            f'fill="#1e293b">r={idx}  {tuple(vals)}</text>'
        )

        # Draw Young diagram rows (a_0 at top, a_{k-1} at bottom)
        max_len = max(vals)
        ox = cx + (card_w - max_len * sq) / 2.0
        oy = 84.0
        for r_i, length in enumerate(vals):
            for c_i in range(length):
                if is_a1 and r_i == 0:
                    fill, stroke = "#bae6fd", "#0284c7"
                elif (not is_a1) and c_i == 0:
                    fill, stroke = "#ea580c", "#9a3412"
                else:
                    fill, stroke = "#fed7aa", "#ea580c"
                svg.append(
                    f'<rect x="{ox + c_i * sq:.1f}" y="{oy + r_i * sq:.1f}" '
                    f'width="{sq - 2}" height="{sq - 2}" rx="3" '
                    f'fill="{fill}" stroke="{stroke}" stroke-width="1" />'
                )

    # Bottom recurrence group brackets
    y_br = 186
    if count_a1 > 0:
        x1 = pad_x
        x2 = pad_x + count_a1 * card_w + (count_a1 - 1) * gap
        svg.append(
            f'<line x1="{x1}" y1="{y_br - 6}" x2="{x2}" y2="{y_br - 6}" '
            f'stroke="#0284c7" stroke-width="2" />'
        )
        svg.append(
            f'<text x="{(x1 + x2) / 2:.1f}" y="{y_br + 10}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" '
            f'fill="#0369a1">a₀ = 1  (P({n - 1},{k - 1}) = {count_a1})</text>'
        )
    if count_ge2 > 0:
        x1 = pad_x + count_a1 * (card_w + gap)
        x2 = w - pad_x
        svg.append(
            f'<line x1="{x1}" y1="{y_br - 6}" x2="{x2}" y2="{y_br - 6}" '
            f'stroke="#ea580c" stroke-width="2" />'
        )
        svg.append(
            f'<text x="{(x1 + x2) / 2:.1f}" y="{y_br + 10}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" '
            f'fill="#c2410c">a₀ ≥ 2  (P({n - k},{k}) = {count_ge2})</text>'
        )

    svg.append("</svg></div>")
    return "".join(svg)


def svg_dyck_paths(n: int = 3) -> str:
    """Render all C_n balanced sequences of order n as Dyck mountain lattice paths."""
    seqs = bal_seqs(n)
    total = len(seqs)
    step = 18.0
    card_w = int(2 * n * step + 28)
    gap = 12
    pad_x = 16
    w = pad_x * 2 + total * card_w + max(0, total - 1) * gap
    h = 186

    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=740,
            label=f"All C_{n} = {total} Dyck mountain lattice paths",
        ),
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"All C_{n} = {total} Dyck Mountain Paths in Lexicographical Rank Order</text>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">'
            f"0 = '(' up-step (+1, +1)   |   1 = ')' down-step (+1, −1), never crossing y = 0</text>"
        ),
    ]

    base_y = 128.0
    for r, row in enumerate(seqs):
        bits = [int(b) for b in row]
        cx = pad_x + r * (card_w + gap)
        ox = cx + 14.0
        parts.append(
            f'<rect x="{cx}" y="54" width="{card_w}" height="122" rx="8" '
            f'fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.1" />'
        )
        # Baseline y = 0
        parts.append(
            f'<line x1="{ox - 4:.1f}" y1="{base_y:.1f}" x2="{ox + 2 * n * step + 4:.1f}" '
            f'y2="{base_y:.1f}" stroke="#cbd5e1" stroke-width="1.1" stroke-dasharray="3 2" />'
        )
        # Path vertices
        pts: list[tuple[float, float]] = [(ox, base_y)]
        y_cur = 0
        for i, b in enumerate(bits):
            y_cur += 1 if b == 0 else -1
            pts.append((ox + (i + 1) * step, base_y - y_cur * step))

        poly_pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        parts.append(
            f'<polygon points="{poly_pts}" fill="#f97316" fill-opacity="0.18" stroke="none" />'
        )
        parts.append(
            f'<polyline points="{poly_pts}" fill="none" stroke="#ea580c" '
            f'stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" />'
        )
        for px, py in pts:
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.6" fill="#ffffff" '
                f'stroke="#9a3412" stroke-width="1.2" />'
            )

        brackets = "".join("(" if b == 0 else ")" for b in bits)
        bit_str = "".join(str(b) for b in bits)
        parts.append(
            f'<text x="{cx + card_w / 2:.1f}" y="149" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" '
            f'fill="#7c2d12">r={r}  {brackets}</text>'
        )
        parts.append(
            f'<text x="{cx + card_w / 2:.1f}" y="166" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748b">'
            f"{bit_str}</text>"
        )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_stars_and_bars(n: int = 3, k: int = 3, order: str = "lex") -> str:
    """Render weak compositions of n into k parts via the stars-and-bars divider bijection."""
    all_c = comps(n, k, order=order)
    total = len(all_c)
    slots = n + k - 1
    ncols = 2
    nrows = (total + 1) // 2
    col_w = 310
    row_h = 34
    pad_x, pad_t = 18, 56
    w = pad_x * 2 + ncols * col_w + 18
    h = pad_t + nrows * row_h + 18

    order_label = "Lexicographical" if order == "lex" else "Colexicographical"
    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=660,
            label=f"Stars-and-bars bijection on W({n}, {k}) in {order_label} order",
        ),
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"Stars-and-Bars Bijection on W({n}, {k}) ({order_label})</text>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">'
            f"{n} orange stars (●) + {k - 1} sky dividers (|) at (k−1)-combination slots → (a₀, a₁, a₂)</text>"
        ),
    ]

    for r, row in enumerate(all_c):
        a = [int(v) for v in row]
        # Divider positions c_j = sum_{m<=j} a_m + j
        dividers: set[int] = set()
        acc = 0
        for j in range(k - 1):
            acc += a[j]
            dividers.add(acc + j)

        col_idx = r // nrows
        row_idx = r % nrows
        ox = pad_x + col_idx * (col_w + 18)
        oy = pad_t + row_idx * row_h

        bg, fg, _ = orange_colors(r, total - 1)
        parts.append(
            f'<rect x="{ox}" y="{oy + 2}" width="32" height="24" rx="5" '
            f'fill="{bg}" stroke="#ea580c" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{ox + 16}" y="{oy + 18}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" '
            f'fill="{fg}">{r}</text>'
        )

        # Draw slots
        slot_w = 24
        sx = ox + 42
        for s in range(slots):
            cx_s = sx + s * slot_w + slot_w / 2.0
            if s in dividers:
                parts.append(
                    f'<rect x="{cx_s - 2.2:.1f}" y="{oy + 4}" width="4.4" height="20" rx="2" '
                    f'fill="#0284c7" />'
                )
            else:
                parts.append(
                    f'<circle cx="{cx_s:.1f}" cy="{oy + 14}" r="6.2" '
                    f'fill="#f97316" stroke="#9a3412" stroke-width="1" />'
                )

        div_str = "(" + ",".join(str(d) for d in sorted(dividers)) + ")"
        comp_str = "(" + ",".join(str(v) for v in a) + ")"
        parts.append(
            f'<text x="{sx + slots * slot_w + 8}" y="{oy + 18}" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#0284c7">'
            f"c={div_str}</text>"
        )
        parts.append(
            f'<text x="{sx + slots * slot_w + 68}" y="{oy + 18}" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" '
            f'fill="currentColor">→ {comp_str}</text>'
        )

    parts.append("</svg></div>")
    return "".join(parts)
