"""SVG diagram generators for Specialization guides (docs/specializations/)."""

from __future__ import annotations

import numpy as np

from combin import (
    arrangements,
    binom,
    comb_boundary_ranks,
    comb_rank,
    comb_unrank,
    find_n,
    multisets,
    pruefer_to_tree,
    pruefer_unrank,
)
from docs._viz_base import (
    arrow_marker,
    draw_grid_cell,
    draw_step_arrow,
    svg_open,
)


def svg_multiset_shift(order: str = "lex") -> str:
    """Render a 4x4 2-multiset upper triangle (with diagonal) beside the c_i = m_i + i shift bijection."""
    n = 4
    pairs = multisets(n, 2, order=order)
    total = len(pairs)

    cell = 50
    pad_l, pad_t = 44, 62
    left_w = pad_l + n * cell + 20
    right_x = left_w + 34
    right_w = 344
    w = right_x + right_w + 18
    h = pad_t + n * cell + 30

    mid = f"ms-arr-{order}"
    mid_shift = f"ms-shift-{order}"
    order_title = "Lexicographical" if order == "lex" else "Colexicographical"

    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=700,
            label=f"2-multisets ({order_title}) and shift bijection",
        ),
        f"<defs>{arrow_marker(mid)}{arrow_marker(mid_shift, '#0284c7', 5.2)}</defs>",
        (
            f'<text x="{pad_l + n * cell / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">'
            f"2-Multisets ({order_title})</text>"
        ),
        (
            f'<text x="{pad_l + n * cell / 2:.1f}" y="39" text-anchor="middle" '
            f'font-size="10.5" fill="#64748b">'
            f"0 ≤ m₀ ≤ m₁ &lt; {n} (diagonal included!)</text>"
        ),
        (
            f'<text x="{right_x + right_w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">'
            f"Shift Bijection cᵢ = mᵢ + i</text>"
        ),
        (
            f'<text x="{right_x + right_w / 2:.1f}" y="39" text-anchor="middle" '
            f'font-size="10.5" fill="#64748b">'
            f"Separates repeated values into strict combinations</text>"
        ),
    ]

    # Left panel: 4x4 upper triangle including diagonal
    for idx in range(n):
        parts.append(
            f'<text x="{pad_l + idx * cell + cell / 2:.1f}" y="{pad_t - 8}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">m₁={idx}</text>'
        )
        parts.append(
            f'<text x="{pad_l - 9}" y="{pad_t + idx * cell + cell / 2 + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">m₀={idx}</text>'
        )

    rank_lookup = {(int(r[0]), int(r[1])): idx for idx, r in enumerate(pairs)}
    for i in range(n):
        for j in range(n):
            px, py = pad_l + j * cell, pad_t + i * cell
            if i <= j:
                rk = rank_lookup[(i, j)]
                parts.extend(draw_grid_cell(px, py, cell, rk, f"({i},{j})", total - 1))
                if i == j:
                    # Small sky corner dot marking diagonal inclusion
                    parts.append(
                        f'<circle cx="{px + cell - 8}" cy="{py + 8}" r="3.2" fill="#0284c7" />'
                    )
            else:
                parts.append(
                    f'<rect x="{px + 2}" y="{py + 2}" width="{cell - 4}" height="{cell - 4}" '
                    f'rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.8" />'
                )

    for rk in range(total - 1):
        i0, j0 = int(pairs[rk, 0]), int(pairs[rk, 1])
        i1, j1 = int(pairs[rk + 1, 0]), int(pairs[rk + 1, 1])
        x0, y0 = pad_l + j0 * cell + cell / 2.0, pad_t + i0 * cell + cell / 2.0
        x1, y1 = pad_l + j1 * cell + cell / 2.0, pad_t + i1 * cell + cell / 2.0
        jump = abs(i1 - i0) + abs(j1 - j0) > 1
        parts.append(draw_step_arrow(x0, y0, x1, y1, mid, clearance=16.5, dashed=jump))

    # Right panel: concrete shift m = (1, 1, 3) -> c = (1, 2, 5)
    card_y = pad_t + 2
    card_h = n * cell - 4
    parts.append(
        f'<rect x="{right_x}" y="{card_y}" width="{right_w}" height="{card_h}" rx="10" '
        f'fill="#fff7ed" stroke="#fdba74" stroke-width="1.2" />'
    )

    m_ex = [1, 1, 3]
    c_ex = [m_ex[i] + i for i in range(3)]
    slot_w = 46
    sx0 = right_x + (right_w - 6 * slot_w) / 2.0
    top_y = card_y + 42
    bot_y = card_y + 132

    parts.append(
        f'<text x="{right_x + 14}" y="{card_y + 24}" font-family="JetBrains Mono, monospace" '
        f'font-size="11" font-weight="700" fill="#9a3412">3-multiset m = (1, 1, 3) on {{0..3}}</text>'
    )
    parts.append(
        f'<text x="{right_x + 14}" y="{card_y + 182}" font-family="JetBrains Mono, monospace" '
        f'font-size="11" font-weight="700" fill="#0369a1">3-combination c = (1, 2, 5) on {{0..5}}</text>'
    )

    # Top slots 0..3 (dimmed 4..5)
    for s in range(6):
        cx = sx0 + s * slot_w + slot_w / 2.0
        in_dom = s < 4
        bg = "#ffffff" if in_dom else "#f1f5f9"
        bd = "#ea580c" if in_dom else "#cbd5e1"
        dash = "" if in_dom else ' stroke-dasharray="3 2"'
        parts.append(
            f'<rect x="{cx - 18:.1f}" y="{top_y}" width="36" height="30" rx="6" '
            f'fill="{bg}" stroke="{bd}" stroke-width="1.1"{dash} />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{top_y + 19}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" '
            f'fill="{"#7c2d12" if in_dom else "#94a3b8"}">{s}</text>'
        )

    # Bottom slots 0..5
    for s in range(6):
        cx = sx0 + s * slot_w + slot_w / 2.0
        chosen = s in c_ex
        bg = "#0284c7" if chosen else "#ffffff"
        fg = "#ffffff" if chosen else "#64748b"
        bd = "#0369a1" if chosen else "#cbd5e1"
        parts.append(
            f'<rect x="{cx - 18:.1f}" y="{bot_y}" width="36" height="30" rx="6" '
            f'fill="{bg}" stroke="{bd}" stroke-width="1.2" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{bot_y + 19}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" '
            f'fill="{fg}">{s}</text>'
        )

    # Shift arrows m_i -> c_i = m_i + i
    offsets = [-7.0, 7.0, 0.0]
    for i, (mv, cv) in enumerate(zip(m_ex, c_ex)):
        x0 = sx0 + mv * slot_w + slot_w / 2.0 + offsets[i]
        x1 = sx0 + cv * slot_w + slot_w / 2.0
        y0 = top_y + 32.0
        y1 = bot_y - 3.0
        mx = (x0 + x1) / 2.0 + (10.0 if i == 1 else 0.0)
        my = (y0 + y1) / 2.0
        parts.append(
            f'<path d="M {x0:.1f} {y0:.1f} Q {mx:.1f} {my:.1f} {x1:.1f} {y1:.1f}" '
            f'fill="none" stroke="#0284c7" stroke-width="1.7" marker-end="url(#{mid_shift})" />'
        )
        parts.append(
            f'<text x="{mx + (12 if i > 0 else -12):.1f}" y="{my + 3:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" '
            f'fill="#0369a1">+{i}</text>'
        )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_arrangements_matrix(n: int = 4) -> str:
    """Render the full n x n off-diagonal 2-arrangement grid contrasting with 2-combinations."""
    arrs = arrangements(n, 2)
    total = len(arrs)
    cell = 52
    pad_l, pad_t = 48, 66
    grid_w = n * cell
    card_x = pad_l + grid_w + 30
    card_w = 236
    w = card_x + card_w + 20
    h = pad_t + n * cell + 30
    mid = "arr-mat-arrow"

    parts: list[str] = [
        svg_open(w, h, max_width=580, label=f"2-arrangements matrix on {n} elements"),
        f"<defs>{arrow_marker(mid)}</defs>",
        (
            f'<text x="{pad_l + grid_w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"2-Arrangements of {{0..{n - 1}}}</text>"
        ),
        (
            f'<text x="{pad_l + grid_w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">All (n)₂ = {total} ordered pairs x₀ ≠ x₁</text>'
        ),
    ]

    for idx in range(n):
        parts.append(
            f'<text x="{pad_l + idx * cell + cell / 2:.1f}" y="{pad_t - 9}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">x₁={idx}</text>'
        )
        parts.append(
            f'<text x="{pad_l - 9}" y="{pad_t + idx * cell + cell / 2 + 4:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" fill="#64748b">x₀={idx}</text>'
        )

    pos: dict[int, tuple[float, float]] = {}
    rank_map = {(int(r[0]), int(r[1])): idx for idx, r in enumerate(arrs)}
    for i in range(n):
        for j in range(n):
            px, py = pad_l + j * cell, pad_t + i * cell
            if i == j:
                parts.append(
                    f'<rect x="{px + 2}" y="{py + 2}" width="{cell - 4}" height="{cell - 4}" '
                    f'rx="5" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1" '
                    f'stroke-dasharray="3 2" />'
                )
                parts.append(
                    f'<text x="{px + cell / 2:.1f}" y="{py + cell / 2 + 4:.1f}" '
                    f'text-anchor="middle" font-family="JetBrains Mono, monospace" '
                    f'font-size="9.5" fill="#94a3b8">x₀=x₁</text>'
                )
            else:
                rk = rank_map[(i, j)]
                pos[rk] = (px + cell / 2.0, py + cell / 2.0)
                parts.extend(draw_grid_cell(px, py, cell, rk, f"({i},{j})", total - 1))

    for rk in range(total - 1):
        i0, j0 = int(arrs[rk, 0]), int(arrs[rk, 1])
        i1, j1 = int(arrs[rk + 1, 0]), int(arrs[rk + 1, 1])
        x0, y0 = pos[rk]
        x1, y1 = pos[rk + 1]
        adj = i0 == i1 and abs(j1 - j0) == 1
        parts.append(
            draw_step_arrow(x0, y0, x1, y1, mid, clearance=17.5, dashed=(not adj))
        )

    # Right-hand factorization card
    cy = pad_t + 6
    parts.append(
        f'<rect x="{card_x}" y="{cy}" width="{card_w}" height="{n * cell - 12}" rx="10" '
        f'fill="#fff7ed" stroke="#fdba74" stroke-width="1.2" />'
    )
    lines = [
        ("Mixed-Radix Factorization", 12.5, "700", "#9a3412", 26),
        ("(4)₂ = C(4, 2) × 2! = 6 × 2 = 12", 10.5, "700", "#ea580c", 52),
        ("Truncated Lehmer digits:", 10.5, "600", "#7c2d12", 82),
        ("  l₀ ∈ {0, 1, 2, 3}  (4 choices)", 10.0, "400", "#7c2d12", 104),
        ("  l₁ ∈ {0, 1, 2}     (3 choices)", 10.0, "400", "#7c2d12", 124),
        ("rank(x) = 3·l₀ + l₁", 11.0, "700", "#0369a1", 156),
        ("Both upper &amp; lower triangles fill!", 10.0, "400", "#64748b", 182),
    ]
    for txt, fz, fw, col, dy in lines:
        ff = (
            "JetBrains Mono, monospace"
            if dy >= 50 and dy < 175
            else "Inter, sans-serif"
        )
        parts.append(
            f'<text x="{card_x + 14}" y="{cy + dy}" font-family="{ff}" '
            f'font-size="{fz}" font-weight="{fw}" fill="{col}">{txt}</text>'
        )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_simplex_boundary_decomp(
    simplex: tuple[int, int, int, int] = (1, 3, 4, 6),
) -> str:
    """Render a projected tetrahedron fanning out to its 4 signed boundary faces in colex rank space."""
    s_arr = np.array(simplex, dtype=np.int64)
    s_rank = int(comb_rank(s_arr, order="colex")[0])
    face_ranks = comb_boundary_ranks(s_rank, k=4, order="colex")
    faces = [
        tuple(int(v) for v in comb_unrank(int(fr), k=3, order="colex"))
        for fr in face_ranks
    ]

    w, h = 720, 268
    m_pos = "simp-pos"
    m_neg = "simp-neg"

    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=720,
            label=f"Simplicial boundary decomposition of {list(simplex)}",
        ),
        f"<defs>{arrow_marker(m_pos, '#0284c7', 5.2)}{arrow_marker(m_neg, '#ea580c', 5.2)}</defs>",
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"Rank-Space Boundary Operator ∂₃ on Tetrahedron {list(simplex)} (colex rank {s_rank})</text>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">'
            f"Single unranking pass computes face rank = idx_below + idx_above with alternating signs (−1)ⁱ</text>"
        ),
    ]

    # Left: 3D-projected tetrahedron vertices
    v_xy = [
        (46.0, 206.0),  # c_0
        (132.0, 74.0),  # c_1 (apex)
        (154.0, 232.0),  # c_2 (front-bottom)
        (228.0, 178.0),  # c_3 (back-right)
    ]
    # Translucent faces
    for a, b, c in [(0, 1, 2), (1, 2, 3), (0, 1, 3)]:
        pts = f"{v_xy[a][0]},{v_xy[a][1]} {v_xy[b][0]},{v_xy[b][1]} {v_xy[c][0]},{v_xy[c][1]}"
        parts.append(
            f'<polygon points="{pts}" fill="#f97316" fill-opacity="0.16" stroke="none" />'
        )
    # Back edge dashed, front edges solid
    for a, b, dash in [
        (0, 3, ' stroke-dasharray="4 3" opacity="0.55"'),
        (0, 1, ""),
        (0, 2, ""),
        (1, 2, ""),
        (1, 3, ""),
        (2, 3, ""),
    ]:
        parts.append(
            f'<line x1="{v_xy[a][0]}" y1="{v_xy[a][1]}" x2="{v_xy[b][0]}" y2="{v_xy[b][1]}" '
            f'stroke="#9a3412" stroke-width="1.8"{dash} />'
        )
    for idx, (vx, vy) in enumerate(v_xy):
        parts.append(
            f'<circle cx="{vx}" cy="{vy}" r="12" fill="#ffffff" stroke="#ea580c" stroke-width="1.8" />'
        )
        parts.append(
            f'<text x="{vx}" y="{vy + 4}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" '
            f'fill="#7c2d12">{simplex[idx]}</text>'
        )

    # Right: 4 boundary face decomposition cards
    card_x = 328
    card_w = 374
    card_h = 44
    gap = 9
    top_y = 58

    for i in range(4):
        fy = top_y + i * (card_h + gap)
        sign_pos = i % 2 == 0
        sign_str = "+1" if sign_pos else "−1"
        col = "#0284c7" if sign_pos else "#ea580c"
        bg = "#e0f2fe" if sign_pos else "#fff7ed"
        fg = "#0369a1" if sign_pos else "#9a3412"
        mid = m_pos if sign_pos else m_neg

        # Connecting arrow from tetrahedron to card
        y_mid = fy + card_h / 2.0
        parts.append(
            f'<path d="M 246 154 Q 282 {(154 + y_mid) / 2:.1f} {card_x - 6} {y_mid:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="1.7" marker-end="url(#{mid})" />'
        )
        parts.append(
            f'<rect x="272" y="{y_mid - 11:.1f}" width="32" height="19" rx="4" '
            f'fill="{bg}" stroke="{col}" stroke-width="1" />'
        )
        parts.append(
            f'<text x="288" y="{y_mid + 2.5:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" '
            f'fill="{fg}">{sign_str}</text>'
        )

        # Compute idx_below and idx_above explicitly from binomials
        idx_below = sum(int(binom(simplex[j], j + 1)) for j in range(i))
        idx_above = sum(int(binom(simplex[j], j)) for j in range(i + 1, 4))
        fr = int(face_ranks[i])
        face_str = "[" + ",".join(str(v) for v in faces[i]) + "]"

        parts.append(
            f'<rect x="{card_x}" y="{fy}" width="{card_w}" height="{card_h}" rx="7" '
            f'fill="{bg}" stroke="{col}" stroke-width="1.2" />'
        )
        parts.append(
            f'<text x="{card_x + 12}" y="{fy + 18}" font-family="JetBrains Mono, monospace" '
            f'font-size="11" font-weight="700" fill="{fg}">'
            f"drop c{i}={simplex[i]} → {face_str}</text>"
        )
        parts.append(
            f'<text x="{card_x + card_w - 12}" y="{fy + 18}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" '
            f'fill="{col}">rank = {fr}</text>'
        )
        parts.append(
            f'<text x="{card_x + 12}" y="{fy + 35}" font-family="JetBrains Mono, monospace" '
            f'font-size="10" fill="#64748b">'
            f"idx_below ({idx_below}) + idx_above ({idx_above}) = {fr}</text>"
        )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_pruefer_peeling(rank: int = 42, n: int = 5) -> str:
    """Render step-by-step largest-leaf pruning from tree T to Prüfer code p."""
    code = [int(v) for v in pruefer_unrank(rank, n=n)]
    edges_arr = pruefer_to_tree(code)
    active_edges = [(int(u), int(v)) for u, v in edges_arr]

    # Simulate Kreher-Stinson largest-leaf pruning
    steps: list[tuple[list[tuple[int, int]], int | None, int | None, list[int]]] = []
    cur_edges = list(active_edges)
    emitted: list[int] = []
    for _ in range(n - 2):
        deg: dict[int, int] = {}
        for u, v in cur_edges:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        leaf = max(v for v, d in deg.items() if d == 1)
        nbr = next(
            v if u == leaf else u for u, v in cur_edges if u == leaf or v == leaf
        )
        steps.append((list(cur_edges), leaf, nbr, list(emitted) + [nbr]))
        emitted.append(nbr)
        cur_edges = [(u, v) for u, v in cur_edges if u != leaf and v != leaf]
    steps.append((list(cur_edges), None, None, list(emitted)))

    n_panels = len(steps)
    panel_w = 166
    gap = 12
    pad_x = 16
    w = pad_x * 2 + n_panels * panel_w + (n_panels - 1) * gap
    h = 266

    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=740,
            label=f"Prüfer leaf-pruning steps for n = {n}, rank {rank}",
        ),
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"Prüfer Bijection on n = {n}, rank {rank}  (code p = {tuple(code)})</text>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="40" text-anchor="middle" '
            f'font-size="11" fill="#64748b">'
            f"Repeatedly prune the largest-labeled leaf (sky) and record its neighbor (orange)</text>"
        ),
    ]

    # Pentagon vertex positions inside a panel
    angles = np.linspace(-np.pi / 2.0, 3.0 * np.pi / 2.0, n, endpoint=False)
    rad = 44.0

    for p_idx, (e_list, leaf, nbr, partial_code) in enumerate(steps):
        ox = pad_x + p_idx * (panel_w + gap)
        cx, cy = ox + panel_w / 2.0, 142.0
        parts.append(
            f'<rect x="{ox}" y="54" width="{panel_w}" height="200" rx="8" '
            f'fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.1" />'
        )
        hdr = f"Step {p_idx + 1}: prune {leaf}" if leaf is not None else "Final edge"
        parts.append(
            f'<text x="{cx:.1f}" y="72" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" '
            f'fill="#1e293b">{hdr}</text>'
        )

        vpos = [
            (cx + rad * float(np.cos(a)), cy + rad * float(np.sin(a))) for a in angles
        ]
        active_verts = {u for u, _ in e_list} | {v for _, v in e_list}

        for u, v in e_list:
            is_pruned = leaf is not None and (u == leaf or v == leaf)
            col = "#0284c7" if is_pruned else "#9a3412"
            dash = ' stroke-dasharray="4 3"' if is_pruned else ""
            parts.append(
                f'<line x1="{vpos[u][0]:.1f}" y1="{vpos[u][1]:.1f}" '
                f'x2="{vpos[v][0]:.1f}" y2="{vpos[v][1]:.1f}" '
                f'stroke="{col}" stroke-width="2.0"{dash} />'
            )

        for v in range(n):
            vx, vy = vpos[v]
            if v == leaf:
                fill, bd, fg = "#e0f2fe", "#0284c7", "#0369a1"
            elif v == nbr:
                fill, bd, fg = "#f97316", "#9a3412", "#ffffff"
            elif v in active_verts:
                fill, bd, fg = "#ffffff", "#ea580c", "#7c2d12"
            else:
                fill, bd, fg = "#f1f5f9", "#cbd5e1", "#cbd5e1"
            parts.append(
                f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="11" fill="{fill}" '
                f'stroke="{bd}" stroke-width="1.6" />'
            )
            parts.append(
                f'<text x="{vx:.1f}" y="{vy + 4:.1f}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" '
                f'fill="{fg}">{v}</text>'
            )

        # Prüfer code slots along the bottom of the panel
        slot_w = 30
        sx0 = cx - (n - 2) * slot_w / 2.0
        for s_i in range(n - 2):
            sx = sx0 + s_i * slot_w
            filled = s_i < len(partial_code)
            is_new = filled and s_i == len(partial_code) - 1 and leaf is not None
            bg = "#ffedd5" if is_new else ("#fff7ed" if filled else "#ffffff")
            bd = "#ea580c" if filled else "#cbd5e1"
            txt = str(partial_code[s_i]) if filled else "·"
            parts.append(
                f'<rect x="{sx + 2:.1f}" y="212" width="{slot_w - 4}" height="24" rx="4" '
                f'fill="{bg}" stroke="{bd}" stroke-width="1.1" />'
            )
            parts.append(
                f'<text x="{sx + slot_w / 2:.1f}" y="228" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" '
                f'fill="{"#9a3412" if filled else "#cbd5e1"}">{txt}</text>'
            )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_binom_inversion() -> str:
    """Render the Pascal LUT vs. 128-bit regime map and find_n threshold inversion plot."""
    w, h = 740, 266
    # Left panel: (n, k) computational regime map
    lx, ly, lw, lh = 52, 60, 270, 168
    # Right panel: step function C(m, 3) around r = 19599
    rx, ry, rw, rh = 414, 60, 296, 168

    r_target = 19_599
    k_ex = 3
    n_lb = int(find_n(r_target, k_ex))
    ms = list(range(47, 53))
    vals = [int(binom(m, k_ex)) for m in ms]

    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=740,
            label="Binomial evaluation regimes and threshold inversion",
        ),
        (
            f'<text x="{lx + lw / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">'
            f"64-Bit Evaluation Regimes</text>"
        ),
        (
            f'<text x="{lx + lw / 2:.1f}" y="39" text-anchor="middle" '
            f'font-size="10.5" fill="#64748b">'
            f"Compile-time LUT (n ≤ 67) vs. 128-bit fallback</text>"
        ),
        (
            f'<text x="{rx + rw / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">'
            f"Binomial Inversion for r = {r_target:,}, k = {k_ex}</text>"
        ),
        (
            f'<text x="{rx + rw / 2:.1f}" y="39" text-anchor="middle" '
            f'font-size="10.5" fill="#64748b">'
            f"find_n({r_target:,}, {k_ex}) = {n_lb} lands directly at threshold w* = 50</text>"
        ),
    ]

    # Left panel background and axes (x = n in [0, 120], y = k in [0, 60])
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />'
    )

    def _lxy(nv: float, kv: float) -> tuple[float, float]:
        return lx + (nv / 120.0) * lw, ly + lh - (kv / 60.0) * lh

    # Valid triangle k <= n, split into:
    # 1. Static Pascal LUT: 0 <= k <= n <= 67 (clipped at k=60 visually)
    p00 = _lxy(0, 0)
    p67_0 = _lxy(67, 0)
    p67_60 = _lxy(67, 60)
    p60_60 = _lxy(60, 60)
    lut_pts = f"{p00[0]:.1f},{p00[1]:.1f} {p67_0[0]:.1f},{p67_0[1]:.1f} {p67_60[0]:.1f},{p67_60[1]:.1f} {p60_60[0]:.1f},{p60_60[1]:.1f}"
    parts.append(
        f'<polygon points="{lut_pts}" fill="#fed7aa" stroke="#ea580c" stroke-width="1.3" />'
    )

    # 2. 128-bit safe ribbon for n in [67, 120], small k (k <= 18 at n=120)
    p120_0 = _lxy(120, 0)
    p120_18 = _lxy(120, 18)
    p67_33 = _lxy(67, 33)
    fb_pts = f"{p67_0[0]:.1f},{p67_0[1]:.1f} {p120_0[0]:.1f},{p120_0[1]:.1f} {p120_18[0]:.1f},{p120_18[1]:.1f} {p67_33[0]:.1f},{p67_33[1]:.1f}"
    parts.append(
        f'<polygon points="{fb_pts}" fill="#bae6fd" stroke="#0284c7" stroke-width="1.2" />'
    )

    # 3. Overflow cliff region (n >= 68, k above safe curve)
    p120_60 = _lxy(120, 60)
    ov_pts = f"{p67_33[0]:.1f},{p67_33[1]:.1f} {p120_18[0]:.1f},{p120_18[1]:.1f} {p120_60[0]:.1f},{p120_60[1]:.1f} {p67_60[0]:.1f},{p67_60[1]:.1f}"
    parts.append(
        f'<polygon points="{ov_pts}" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1" '
        f'stroke-dasharray="3 2" />'
    )

    # Region labels
    parts.append(
        f'<text x="{lx + 96}" y="{ly + 114}" text-anchor="middle" '
        f'font-size="11" font-weight="700" fill="#9a3412">68×68 LUT</text>'
    )
    parts.append(
        f'<text x="{lx + 96}" y="{ly + 129}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#9a3412">O(1) lookup</text>'
    )
    parts.append(
        f'<text x="{lx + 210}" y="{ly + 144}" text-anchor="middle" '
        f'font-size="10.5" font-weight="700" fill="#0369a1">u128 safe</text>'
    )
    parts.append(
        f'<text x="{lx + 210}" y="{ly + 52}" text-anchor="middle" '
        f'font-size="10.5" font-weight="600" fill="#475569">u64 overflow</text>'
    )
    parts.append(
        f'<text x="{lx + lw / 2:.1f}" y="{ly + lh + 22}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">'
        f"n  (cutoff n = 67)</text>"
    )
    parts.append(
        f'<text x="{lx - 10}" y="{ly + lh / 2:.1f}" text-anchor="end" '
        f'font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">k</text>'
    )

    # Right panel: C(m, 3) bar chart with horizontal target line r = 19599
    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="6" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />'
    )
    vmin, vmax = 14_000.0, 23_500.0

    def _ry(v: float) -> float:
        return ry + rh - 10.0 - ((v - vmin) / (vmax - vmin)) * (rh - 24.0)

    bar_slot = rw / len(ms)
    for idx, (m, v) in enumerate(zip(ms, vals)):
        bx = rx + idx * bar_slot + 9.0
        bw = bar_slot - 18.0
        by = _ry(float(v))
        bh = ry + rh - 10.0 - by
        if m == 50:
            bg, bd, fg = "#f97316", "#9a3412", "#9a3412"
        elif m == n_lb:
            bg, bd, fg = "#bae6fd", "#0284c7", "#0369a1"
        else:
            bg, bd, fg = "#fed7aa", "#ea580c", "#64748b"
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="4" fill="{bg}" stroke="{bd}" stroke-width="1.2" />'
        )
        parts.append(
            f'<text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="8.5" fill="{fg}">{v:,}</text>'
        )
        parts.append(
            f'<text x="{bx + bw / 2:.1f}" y="{ry + rh + 14}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" '
            f'fill="{fg}">m={m}</text>'
        )

    # Horizontal threshold line r = 19,599
    y_r = _ry(float(r_target))
    parts.append(
        f'<line x1="{rx + 4}" y1="{y_r:.1f}" x2="{rx + rw - 4}" y2="{y_r:.1f}" '
        f'stroke="#0284c7" stroke-width="1.6" stroke-dasharray="5 3" />'
    )
    parts.append(
        f'<text x="{rx + 10}" y="{y_r - 5:.1f}" font-family="JetBrains Mono, monospace" '
        f'font-size="9.5" font-weight="700" fill="#0369a1">r = {r_target:,}</text>'
    )
    parts.append(
        f'<text x="{rx + rw / 2:.1f}" y="{ry + rh + 30}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="10" fill="#64748b">'
        f"sky: n_lb = {n_lb}   |   orange: w* = 50 (C(50,3) = 19,600)</text>"
    )

    parts.append("</svg></div>")
    return "".join(parts)
