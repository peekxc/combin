"""SVG diagram generators for Application guides (docs/applications/)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from combin import comb_count
from docs._viz_base import arrow_marker, orange_colors, svg_open


def svg_triangle_areas(
    points: NDArray[np.floating[Any]],
    triangles: NDArray[np.int64],
    areas: NDArray[np.floating[Any]],
    *,
    raw_count: int | None = None,
    k_nn: int | None = None,
    mesh_only: bool = False,
) -> str:
    """Render deduplicated local k-NN triangles colored by area beside the rank-unique pipeline."""
    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    area_arr = np.asarray(areas, dtype=np.float64)
    n_pts, n_tris = len(pts), len(tris)
    raw_n = n_tris if raw_count is None else int(raw_count)
    max_idx = int(np.argmax(area_arr))
    max_area = max(float(area_arr[max_idx]), 1e-9)

    w, h = (248, 224) if mesh_only else (730, 286)
    left_cx = 124.0 if mesh_only else 178.0
    mid = "tri-dedup-arrow"

    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    span_x = max(float(xmax - xmin), 1e-6)
    span_y = max(float(ymax - ymin), 1e-6)
    box_w, box_h = (224.0, 204.0) if mesh_only else (264.0, 204.0)
    scale = min(box_w / span_x, box_h / span_y)
    ox = left_cx - (span_x * scale) / 2.0
    oy_top = 10.0 if mesh_only else 58.0
    oy = oy_top + (box_h - span_y * scale) / 2.0
    coords = [
        (
            ox + (float(pts[idx, 0]) - float(xmin)) * scale,
            oy + (float(ymax) - float(pts[idx, 1])) * scale,
        )
        for idx in range(n_pts)
    ]

    nn_desc = f"k={k_nn} nearest-neighbor" if k_nn is not None else "local"
    ratio = raw_n / max(1, n_tris)
    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=w,
            label=(
                f"{n_tris} unique {nn_desc} triangles over {n_pts} points "
                f"colored by area"
            ),
        ),
        (
            "<style>"
            ".tri-mesh{transition:fill-opacity 0.14s ease,stroke-width 0.14s ease;}"
            ".tri-mesh:hover{fill-opacity:0.65;stroke:#0284c7;stroke-width:1.6;}"
            "</style>"
        ),
    ]
    if not mesh_only:
        parts.extend(
            [
                f"<defs>{arrow_marker(mid, '#ea580c', 5.2)}</defs>",
                (
                    f'<text x="{left_cx:.1f}" y="22" text-anchor="middle" '
                    f'font-size="13.5" font-weight="700" fill="currentColor">'
                    f"Deduplicated Local Triangles (n = {n_pts})</text>"
                ),
                (
                    f'<text x="{left_cx:.1f}" y="39" text-anchor="middle" '
                    f'font-size="10.5" fill="#64748b">'
                    f"Shaded by area; max triangle highlighted in blue</text>"
                ),
                (
                    '<text x="542" y="22" text-anchor="middle" '
                    'font-size="13.5" font-weight="700" fill="currentColor">'
                    "Rank-Space Deduplication &amp; Areas</text>"
                ),
                (
                    f'<text x="542" y="39" text-anchor="middle" '
                    f'font-size="10.5" fill="#64748b">'
                    f"{raw_n:,} raw {nn_desc} triples → {n_tris:,} unique ({ratio:.1f}× reduction)</text>"
                ),
            ]
        )

    # Left panel: draw triangles sorted ascending by area so largest stands out cleanly
    order = np.argsort(area_arr)
    for r in order:
        idx_r = int(r)
        if idx_r == max_idx:
            continue
        u, v, t = int(tris[idx_r, 0]), int(tris[idx_r, 1]), int(tris[idx_r, 2])
        p0, p1, p2 = coords[u], coords[v], coords[t]
        pts_str = (
            f"{p0[0]:.1f},{p0[1]:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
        )
        stop = min(8, max(1, round((float(area_arr[idx_r]) / max_area) * 8)))
        fill, _, _ = orange_colors(stop, 9)
        parts.append(
            f'<polygon class="tri-mesh" points="{pts_str}" fill="{fill}" '
            f'fill-opacity="0.28" stroke="#ea580c" stroke-opacity="0.52" '
            f'stroke-width="0.9">'
            f"<title>({u}, {v}, {t}): area = {area_arr[idx_r]:.4f}</title></polygon>"
        )

    # Highlight maximum-area local triangle on top
    mu, mv, mt = int(tris[max_idx, 0]), int(tris[max_idx, 1]), int(tris[max_idx, 2])
    mp0, mp1, mp2 = coords[mu], coords[mv], coords[mt]
    max_pts = (
        f"{mp0[0]:.1f},{mp0[1]:.1f} {mp1[0]:.1f},{mp1[1]:.1f} {mp2[0]:.1f},{mp2[1]:.1f}"
    )
    parts.append(
        f'<polygon class="tri-mesh" points="{max_pts}" fill="#7dd3fc" '
        f'fill-opacity="0.52" stroke="#0284c7" stroke-width="2.1">'
        f"<title>Max area ({mu}, {mv}, {mt}): {area_arr[max_idx]:.4f}</title></polygon>"
    )

    # Clean vertices on top
    for idx, (vx, vy) in enumerate(coords):
        is_max_v = idx in (mu, mv, mt)
        v_fill = "#0284c7" if is_max_v else "#ffffff"
        v_stroke = "#0369a1" if is_max_v else "#9a3412"
        v_r = "4.2" if is_max_v else "3.0"
        parts.append(
            f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="{v_r}" fill="{v_fill}" '
            f'stroke="{v_stroke}" stroke-width="1.3" />'
        )

    if mesh_only:
        parts.append("</svg></div>")
        return "".join(parts)

    # Right top panel: 3-stage deduplication funnel
    boxes = [
        (
            374,
            96,
            "#f8fafc",
            "#94a3b8",
            "#334155",
            "#64748b",
            "Raw triples",
            f"{raw_n:,}",
        ),
        (
            492,
            100,
            "#fff7ed",
            "#ea580c",
            "#9a3412",
            "#ea580c",
            "comb_rank",
            "1D unique",
        ),
        (614, 96, "#e0f2fe", "#0284c7", "#0369a1", "#0284c7", "Unique", f"{n_tris:,}"),
    ]
    for bx, bw, bg, bd, fg, sub_fg, top_t, bot_t in boxes:
        cx = bx + bw / 2.0
        parts.append(
            f'<rect x="{bx}" y="60" width="{bw}" height="56" rx="8" '
            f'fill="{bg}" stroke="{bd}" stroke-width="1.4" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="82" text-anchor="middle" '
            f'font-size="11" font-weight="700" fill="{fg}">{top_t}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="101" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="10.5" '
            f'font-weight="600" fill="{sub_fg}">{bot_t}</text>'
        )
    parts.append(
        f'<line x1="472" y1="88" x2="487" y2="88" stroke="#ea580c" '
        f'stroke-width="1.8" marker-end="url(#{mid})" />'
    )
    parts.append(
        f'<line x1="594" y1="88" x2="609" y2="88" stroke="#ea580c" '
        f'stroke-width="1.8" marker-end="url(#{mid})" />'
    )

    # Right bottom panel: 8-bin histogram of unique triangle areas
    n_bins = 8
    counts, edges = np.histogram(area_arr, bins=n_bins)
    max_c = max(int(counts.max()), 1)
    hx0, hx1 = 382.0, 702.0
    hy_bot, max_bh = 244.0, 68.0
    slot_w = (hx1 - hx0) / n_bins
    bar_w = slot_w - 6.0

    parts.append(
        '<text x="542" y="148" text-anchor="middle" '
        'font-size="11.5" font-weight="700" fill="currentColor">'
        "Area Distribution Across Unique Triangles</text>"
    )
    parts.append(
        f'<line x1="{hx0:.1f}" y1="{hy_bot:.1f}" x2="{hx1:.1f}" y2="{hy_bot:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.2" />'
    )
    for b_idx, cnt in enumerate(counts):
        bx = hx0 + b_idx * slot_w + 3.0
        bh = max(3.0, (int(cnt) / max_c) * max_bh) if cnt > 0 else 0.0
        by = hy_bot - bh
        is_last = b_idx == n_bins - 1
        b_fill = "#7dd3fc" if is_last else orange_colors(b_idx + 1, 9)[0]
        b_stroke = "#0284c7" if is_last else "#ea580c"
        b_fg = "#0369a1" if is_last else "#7c2d12"
        if bh > 0:
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{b_fill}" stroke="{b_stroke}" '
                f'stroke-width="1.1">'
                f"<title>[{edges[b_idx]:.3f}, {edges[b_idx + 1]:.3f}]: {int(cnt)} triangles</title></rect>"
            )
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
                f'font-family="JetBrains Mono, monospace" font-size="9" font-weight="600" '
                f'fill="{b_fg}">{int(cnt)}</text>'
            )

    parts.append(
        f'<text x="{hx0:.1f}" y="261" font-family="JetBrains Mono, monospace" '
        f'font-size="9.5" fill="#64748b">min {float(edges[0]):.3f}</text>'
    )
    parts.append(
        f'<text x="{hx1:.1f}" y="261" text-anchor="end" '
        f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#0369a1">'
        f"max {float(edges[-1]):.3f}</text>"
    )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_rank_sampling(
    n: int,
    k: int,
    sampled_ranks: NDArray[np.uint64],
    sampled_combs: NDArray[np.int64],
) -> str:
    """Render a two-box rank-space sampling diagram from implicit [0, N) to B unranked rows."""
    total = int(comb_count(n, k))
    ranks = [int(r) for r in sampled_ranks]
    rows = [tuple(int(v) for v in row) for row in sampled_combs]
    b = len(ranks)

    w, h = 640, 184
    mid = "samp-arr"

    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=660,
            label=(
                f"Rank-space sampling from implicit [0, N) to a materialized "
                f"({b}, {k}) array for C({n}, {k})"
            ),
        ),
        f"<defs>{arrow_marker(mid, '#ea580c', 5.6)}</defs>",
        (
            f'<text x="{w / 2:.1f}" y="20" text-anchor="middle" '
            f'font-size="13.5" font-weight="700" fill="currentColor">'
            f"Rank-Space Sampling from C({n}, {k}) = {total:,}</text>"
        ),
    ]

    # Box 1: Implicit dashed rank space [0, N)
    s1_x, s1_y, s1_w, s1_h = 18, 48, 248, 114
    parts.append(
        f'<rect x="{s1_x}" y="{s1_y}" width="{s1_w}" height="{s1_h}" rx="9" '
        f'fill="#f8fafc" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="5 3" />'
    )
    parts.append(
        f'<text x="{s1_x + s1_w / 2:.1f}" y="{s1_y + 24}" text-anchor="middle" '
        f'font-size="12" font-weight="700" fill="#475569">Implicit Rank Space [0, N)</text>'
    )

    # Number line with orange sample ticks
    nl_x, nl_w, nl_y = s1_x + 18, s1_w - 36, s1_y + 62
    parts.append(
        f'<rect x="{nl_x}" y="{nl_y - 6}" width="{nl_w}" height="12" rx="6" '
        f'fill="#e2e8f0" stroke="#cbd5e1" stroke-width="1" />'
    )
    for rk in ranks:
        tx = nl_x + (rk / max(1, total - 1)) * nl_w
        parts.append(
            f'<line x1="{tx:.1f}" y1="{nl_y - 12}" x2="{tx:.1f}" y2="{nl_y + 12}" '
            f'stroke="#ea580c" stroke-width="2.4" stroke-linecap="round" />'
        )
    parts.append(
        f'<text x="{nl_x}" y="{nl_y + 30}" font-family="JetBrains Mono, monospace" '
        f'font-size="9.5" fill="#64748b">0</text>'
    )
    parts.append(
        f'<text x="{nl_x + nl_w}" y="{nl_y + 30}" text-anchor="end" '
        f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748b">'
        f"{total - 1:,}</text>"
    )

    # Directed arrow with label below
    s2_x, s2_y, s2_w, s2_h = 372, 36, 250, 138
    ay = s1_y + s1_h / 2.0
    ax1 = s1_x + s1_w + 10
    ax2 = s2_x - 12
    parts.append(
        f'<line x1="{ax1}" y1="{ay:.1f}" x2="{ax2}" y2="{ay:.1f}" '
        f'stroke="#ea580c" stroke-width="2.1" marker-end="url(#{mid})" />'
    )
    parts.append(
        f'<text x="{(ax1 + ax2) / 2.0:.1f}" y="{ay + 21:.1f}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="600" '
        f'fill="#9a3412">unrank</text>'
    )

    # Box 2: Materialized (B, k) output table
    parts.append(
        f'<rect x="{s2_x}" y="{s2_y}" width="{s2_w}" height="{s2_h}" rx="9" '
        f'fill="#e0f2fe" stroke="#0284c7" stroke-width="1.3" />'
    )
    parts.append(
        f'<text x="{s2_x + s2_w / 2:.1f}" y="{s2_y + 20}" text-anchor="middle" '
        f'font-size="11.5" font-weight="700" fill="#0369a1">'
        f"Materialized ({b}, {k}) Array</text>"
    )
    for idx, (rk, comb) in enumerate(zip(ranks[:6], rows[:6])):
        ry = s2_y + 39 + idx * 17.5
        c_str = "[" + ", ".join(f"{v:2d}" for v in comb) + "]"
        parts.append(
            f'<text x="{s2_x + 72}" y="{ry:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" '
            f'fill="#0284c7">{rk:,d}</text>'
        )
        parts.append(
            f'<text x="{s2_x + s2_w - 14}" y="{ry:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" '
            f'style="white-space: pre;" fill="#0c4a6e">{c_str}</text>'
        )

    parts.append("</svg></div>")
    return "".join(parts)


def svg_stratified_accessories(
    stratum_sizes: list[int],
    draws_per_stratum: int = 5,
) -> str:
    """Render expected uniform vs. equal-allocation stratified counts across accessory strata."""
    n_strata = len(stratum_sizes)
    total_space = sum(stratum_sizes)
    total_draws = draws_per_stratum * n_strata
    expected = [total_draws * sz / max(1, total_space) for sz in stratum_sizes]

    w, h = 720, 264
    x0, x1 = 64.0, 684.0
    y_top, y_bot = 84.0, 212.0
    plot_h = y_bot - y_top
    y_max = max(10.0, max(expected) * 1.12, float(draws_per_stratum) * 1.2)
    group_w = (x1 - x0) / max(1, n_strata)
    bar_w = 34.0
    bar_gap = 8.0

    parts: list[str] = [
        svg_open(
            w,
            h,
            max_width=720,
            label=(
                f"Grouped bar chart comparing expected uniform vs. stratified counts "
                f"across {n_strata} accessory-count strata for {total_draws} draws"
            ),
        ),
        (
            f'<text x="{w / 2:.1f}" y="22" text-anchor="middle" '
            f'font-size="14" font-weight="700" fill="currentColor">'
            f"Gallery of {total_draws} Adventurers: Uniform vs. Stratified by Accessories"
            f"</text>"
        ),
        (
            f'<text x="{w / 2:.1f}" y="39" text-anchor="middle" '
            f'font-size="11" fill="#64748b">'
            f"Uniform draws cluster around k = 2; stratified draws allocate "
            f"{draws_per_stratum} samples to every stratum</text>"
        ),
        # Legend
        (
            '<rect x="190" y="51" width="12" height="10" rx="2.5" '
            'fill="#fb923c" stroke="#ea580c" stroke-width="1" />'
        ),
        (
            '<text x="208" y="60" font-size="10.5" fill="#475569">'
            f"Expected uniform ({total_draws} draws)</text>"
        ),
        (
            '<rect x="404" y="51" width="12" height="10" rx="2.5" '
            'fill="#7dd3fc" stroke="#0284c7" stroke-width="1" />'
        ),
        (
            '<text x="422" y="60" font-size="10.5" fill="#475569">'
            f"Stratified ({draws_per_stratum} per stratum)</text>"
        ),
    ]

    # Horizontal grid lines (0, 2, 4, 6, 8, 10)
    for tick in range(0, int(y_max) + 1, 2):
        ty = y_bot - (tick / y_max) * plot_h
        stroke = "#94a3b8" if tick == 0 else "#e2e8f0"
        sw = "1.2" if tick == 0 else "1"
        parts.append(
            f'<line x1="{x0:.1f}" y1="{ty:.1f}" x2="{x1:.1f}" y2="{ty:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" />'
        )
        parts.append(
            f'<text x="{x0 - 10:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748b">'
            f"{tick}</text>"
        )

    # Grouped bars per stratum k
    for k, (sz, exp_val) in enumerate(zip(stratum_sizes, expected)):
        cx = x0 + (k + 0.5) * group_w
        lx = cx - bar_w - bar_gap / 2.0
        rx = cx + bar_gap / 2.0

        exp_h = (exp_val / y_max) * plot_h
        exp_y = y_bot - exp_h
        parts.append(
            f'<rect x="{lx:.1f}" y="{exp_y:.1f}" width="{bar_w:.1f}" '
            f'height="{exp_h:.1f}" rx="4" fill="#fb923c" stroke="#ea580c" '
            f'stroke-width="1.2"><title>k={k}: expected {exp_val:.2f} uniform draws'
            f"</title></rect>"
        )
        parts.append(
            f'<text x="{lx + bar_w / 2:.1f}" y="{exp_y - 5:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" '
            f'fill="#9a3412">{exp_val:.2f}</text>'
        )

        st_h = (draws_per_stratum / y_max) * plot_h
        st_y = y_bot - st_h
        parts.append(
            f'<rect x="{rx:.1f}" y="{st_y:.1f}" width="{bar_w:.1f}" '
            f'height="{st_h:.1f}" rx="4" fill="#7dd3fc" stroke="#0284c7" '
            f'stroke-width="1.2"><title>k={k}: {draws_per_stratum} stratified draws'
            f"</title></rect>"
        )
        parts.append(
            f'<text x="{rx + bar_w / 2:.1f}" y="{st_y - 5:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" '
            f'fill="#0369a1">{draws_per_stratum}</text>'
        )

        parts.append(
            f'<text x="{cx:.1f}" y="{y_bot + 18:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="700" fill="currentColor">k = {k}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{y_bot + 34:.1f}" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="9.2" fill="#64748b">'
            f"N = {sz:,}</text>"
        )

    parts.append("</svg></div>")
    return "".join(parts)
