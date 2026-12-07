"""Gallery card grid generator showcasing live SVGs across all combin guides."""

from __future__ import annotations

import re

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist

from combin import (
    comb_boundary_ranks,
    comb_count,
    comb_rank,
    comb_unrank,
    combs,
    morton_rank,
)
from docs._viz_apps import (
    svg_rank_sampling,
    svg_triangle_areas,
)
from docs._viz_character import svg_character_trio, svg_encounter_preview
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
    svg_multiset_shift,
    svg_pruefer_peeling,
    svg_simplex_boundary_decomp,
)

_SVG_RE = re.compile(r"<svg\b.*?</svg>", flags=re.DOTALL)
_VIEWBOX_RE = re.compile(r'viewBox="[^"]+"')


def _extract_svg(
    html_fragment: str,
    crop: tuple[int, int, int, int] | None = None,
) -> str:
    """Strip outer wrapper div and optionally crop the SVG viewBox tightly onto its content."""
    match = _SVG_RE.search(html_fragment)
    svg = match.group(0) if match else html_fragment
    if crop is not None:
        x, y, cw, ch = crop
        svg = _VIEWBOX_RE.sub(
            f'viewBox="{x} {y} {cw} {ch}" preserveAspectRatio="xMidYMid meet"',
            svg,
            count=1,
        )
    return svg


def _render_mosaic(
    cards: list[tuple[str, str, str, str, tuple[int, int, int, int]]],
) -> str:
    """Render a compact, label-free 2x6 square tile mosaic for families and specializations."""
    parts = ['<div class="combin-mosaic-grid">']
    for title, tag, href, raw_svg, crop in cards:
        inner_svg = _extract_svg(raw_svg, crop=crop)
        parts.append(
            f'<a class="combin-mosaic-tile" href="{href}" '
            f'title="{title} ({tag})" aria-label="{title}">'
            f'<div class="combin-mosaic-thumb">{inner_svg}</div>'
            f"</a>"
        )
    parts.append("</div>")
    return "".join(parts)


def _render_cards(cards: list[tuple[str, str, str, str]]) -> str:
    """Render a compact hover-labeled card grid for Application guides."""
    parts = ['<div class="combin-gallery-grid">']
    for title, tag, href, raw_svg in cards:
        inner_svg = _extract_svg(raw_svg)
        parts.append(
            f'<a class="combin-gallery-card" href="{href}" '
            f'title="{title} ({tag})" aria-label="{title}">'
            f'<div class="combin-gallery-thumb">{inner_svg}</div>'
            f"</a>"
        )
    parts.append("</div>")
    return "".join(parts)


def gallery_families_mosaic(svg_comb_matrices_fn, svg_pairing_grid_fn) -> str:
    """Render 12 Indexed Families and Extensions as a tight 2x6 square mosaic."""
    lex_p = combs(5, 2, order="lex")
    colex_p = combs(5, 2, order="colex")
    yy, xx = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    morton_grid = morton_rank(np.column_stack([xx.ravel(), yy.ravel()])).reshape(6, 6)

    cards: list[tuple[str, str, str, str, tuple[int, int, int, int]]] = [
        (
            "Products",
            "∏ nᵢ",
            "sets/product/",
            svg_product_grid("gray", dims=(3, 4)),
            (54, 62, 230, 178),
        ),
        (
            "Combinations",
            "C(n,k)",
            "sets/combinations/",
            svg_comb_matrices_fn(lex_p, colex_p),
            (46, 64, 258, 258),
        ),
        (
            "Subsets",
            "2ⁿ",
            "sets/subsets/",
            svg_subset_cube("gray"),
            (84, 46, 352, 252),
        ),
        (
            "Permutations",
            "n!",
            "sets/permutations/",
            svg_perm_permutohedron("gray"),
            (114, 58, 252, 232),
        ),
        (
            "Partitions",
            "P(n,k)",
            "sets/partitions/",
            svg_partitions_young(8, 3),
            (436, 52, 132, 118),
        ),
        (
            "Balanced Seq.",
            "Cₙ",
            "sets/balseq/",
            svg_dyck_paths(3),
            (162, 52, 140, 126),
        ),
        (
            "Compositions",
            "W(n,k)",
            "sets/compositions/",
            svg_stars_and_bars(3, 3, order="lex"),
            (16, 54, 210, 174),
        ),
        (
            "Multisets",
            "((n,k))",
            "specializations/multisets/",
            svg_multiset_shift("lex"),
            (42, 60, 204, 204),
        ),
        (
            "Arrangements",
            "(n)ₖ",
            "specializations/arrangements/",
            svg_arrangements_matrix(4),
            (46, 64, 212, 212),
        ),
        (
            "Simplicial",
            "∂ₖ₋₁",
            "specializations/simplicial/",
            svg_simplex_boundary_decomp((1, 3, 4, 6)),
            (26, 56, 224, 198),
        ),
        (
            "Trees",
            "nⁿ⁻²",
            "specializations/trees/",
            svg_pruefer_peeling(42, n=5),
            (22, 82, 154, 160),
        ),
        (
            "Pairing",
            "ℕ²↔ℕ",
            "specializations/pairing/",
            svg_pairing_grid_fn("morton", morton_grid),
            (48, 68, 272, 272),
        ),
    ]
    return _render_mosaic(cards)


def gallery_applications(svg_rips_complex_fn) -> str:
    """Render the Applications gallery grid (5 compact cards matching nav order)."""
    rng = np.random.default_rng(7)
    n_ring = 36
    theta = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    radii = np.where(np.arange(n_ring) % 2 == 0, 1.0, 1.55) + rng.normal(
        0.0, 0.08, size=n_ring
    )
    pts_ring = np.column_stack([radii * np.cos(theta), radii * np.sin(theta)])
    _, nbrs = KDTree(pts_ring).query(pts_ring, k=5)
    raw_tris = nbrs[:, combs(5, 3)].reshape(-1, 3)
    uniq_tris = comb_unrank(
        np.unique(comb_rank(raw_tris, order="colex")), k=3, order="colex"
    )
    rx, ry = pts_ring.T
    ii, jj, kk = uniq_tris.T
    areas = 0.5 * np.abs(
        (rx[jj] - rx[ii]) * (ry[kk] - ry[ii]) - (ry[jj] - ry[ii]) * (rx[kk] - rx[ii])
    )
    tri_card_svg = _extract_svg(
        svg_triangle_areas(
            pts_ring,
            uniq_tris,
            areas,
            raw_count=len(raw_tris),
            k_nn=5,
            mesh_only=True,
        )
    )

    pts_rips = np.array(
        [
            [0.45, 0.55],
            [1.25, 0.35],
            [0.85, 1.25],
            [1.70, 1.15],
            [2.25, 1.85],
            [3.15, 1.75],
            [3.25, 0.85],
            [2.35, 0.65],
            [4.05, 1.30],
            [4.15, 0.15],
        ]
    )
    eps = 0.55
    e_lex = np.flatnonzero(pdist(pts_rips) <= 2.0 * eps).astype(np.uint64)
    e_vis = comb_unrank(e_lex, k=2, n=len(pts_rips), order="lex")
    e_rk = comb_rank(e_vis, order="colex")
    t_all = np.arange(comb_count(len(pts_rips), 3), dtype=np.uint64)
    t_faces = comb_boundary_ranks(t_all, 3, order="colex")
    t_rk = t_all[np.all(np.isin(t_faces, e_rk), axis=1)]
    t_vis = comb_unrank(t_rk, k=3, order="colex")
    rips_card_svg = _extract_svg(
        svg_rips_complex_fn(pts_rips, eps, e_vis, t_vis),
        crop=(12, 52, 588, 338),
    )

    rng_s = np.random.default_rng(42)
    s_ranks = rng_s.choice(comb_count(50, 5), size=6, replace=False).astype(np.uint64)
    s_combs = comb_unrank(s_ranks, k=5, order="colex")
    samp_card_svg = _extract_svg(
        svg_rank_sampling(50, 5, s_ranks, s_combs),
        crop=(14, 32, 612, 146),
    )

    cards = [
        (
            "Sampling",
            "O(B·k)",
            "applications/random_sampling/",
            samp_card_svg,
        ),
        (
            "Vectorizing Loops",
            "1D ufuncs",
            "applications/vectorized_loops/",
            tri_card_svg,
        ),
        (
            "Simplicial Operators",
            "VR_ε(X)",
            "applications/sparse_complexes/",
            rips_card_svg,
        ),
        (
            "RPG 1: Characters",
            "WASM",
            "applications/character_creator/",
            svg_character_trio(),
        ),
        (
            "RPG 2: Encounters",
            "WASM",
            "applications/encounter_builder/",
            svg_encounter_preview(),
        ),
    ]
    return _render_cards(cards)
