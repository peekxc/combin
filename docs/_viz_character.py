"""Programmatic Jinja2 SVG renderer and compact mosaic grids for Character Index adventurers."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from jinja2 import Environment, FileSystemLoader

from combin import (
    CartesianProduct,
    Combinations,
    Permutations,
    Subsets,
    product_unrank,
)

SKINS = ("light", "warm", "deep")
HAIRS = ("crop", "sweep", "curls")
COATS = ("forest", "indigo", "clay")
SKILLS = ("moon", "leaf", "flame", "wave", "spark")
ITEMS = ("key", "potion", "compass")
ACCESSORIES = ("glasses", "scarf", "satchel", "pin")

SKIN_HEX = {"light": "#f1c7a3", "warm": "#c99168", "deep": "#86573f"}
COAT_HEX = {"forest": "#699d86", "indigo": "#7485b0", "clay": "#cb8869"}

ICON_MARKUP: dict[str, str] = {
    "moon": (
        '<path d="M19 16.5A9 9 0 0 1 7.5 4.3 9.2 9.2 0 1 0 19 16.5Z" '
        'fill="#b7adef" stroke="#554c85" stroke-width="1.5" stroke-linejoin="round"/>'
    ),
    "leaf": (
        '<path d="M4 19C0 6 12 3 21 3c0 10-5 18-17 16Z" '
        'fill="#a5d39a" stroke="#406b43" stroke-width="1.5"/>'
        '<path d="m3 21 14-13" stroke="#406b43" stroke-width="1.5" '
        'stroke-linecap="round"/>'
    ),
    "flame": (
        '<path d="M12 2c4 5 2 7 6 10 6 8-5 15-12 8-5-5 1-8 2-12 1 3 2 4 3 4 '
        '2-4 0-7 1-10Z" fill="#eb9467" stroke="#9a4a32" stroke-width="1.4" '
        'stroke-linejoin="round"/>'
    ),
    "wave": (
        '<path d="M2 16C7 4 14 2 18 10c-5-2-7 6-2 7 3 1 4-2 6-2v5H2Z" '
        'fill="#8ec9df" stroke="#3b7288" stroke-width="1.5" stroke-linejoin="round"/>'
    ),
    "spark": (
        '<path d="m12 2 2.6 7.4L22 12l-7.4 2.6L12 22l-2.6-7.4L2 12l7.4-2.6Z" '
        'fill="#f5ce74" stroke="#9b7134" stroke-width="1.5" stroke-linejoin="round"/>'
    ),
    "key": (
        '<circle cx="7" cy="7" r="4.5" fill="#f3ce79" stroke="#805e32" '
        'stroke-width="1.8"/><path d="m10.5 10.5 10 10m-4-4 3-3m-6 0 3-3" '
        'fill="none" stroke="#805e32" stroke-width="3" stroke-linecap="round"/>'
    ),
    "potion": (
        '<path d="M9 3h6v6l5 7a4 4 0 0 1-3.5 5h-9A4 4 0 0 1 4 16l5-7Z" '
        'fill="#dfece9" stroke="#52626a" stroke-width="1.5" stroke-linejoin="round"/>'
        '<path d="M6 15h12l2 3-2 3H6l-2-3Z" fill="#a98acb"/>'
        '<path d="M8 3h8" stroke="#805e32" stroke-width="3" stroke-linecap="round"/>'
    ),
    "compass": (
        '<circle cx="12" cy="12" r="9" fill="#fff1c7" stroke="#805e32" '
        'stroke-width="2"/><path d="m16 6-3 7-5 5 2-7Z" fill="#bd5f4b" '
        'stroke="#805e32" stroke-linejoin="round"/>'
    ),
}

_TEMPLATE_DIR = Path(__file__).resolve().parent / "_templates"
_ENV = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=False)


@lru_cache(maxsize=1)
def _character_space() -> tuple[
    CartesianProduct, Combinations, Permutations, Subsets, CartesianProduct
]:
    appearances = CartesianProduct(SKINS, HAIRS, COATS, order="lex")
    skills = Combinations(SKILLS, k=2, order="lex")
    inventory = Permutations(ITEMS, order="lex")
    accessories = Subsets(ACCESSORIES, order="size")
    characters = CartesianProduct(
        appearances, skills, inventory, accessories, order="lex"
    )
    return appearances, skills, inventory, accessories, characters


def _decode_traits(
    rank_or_char: int | np.integer | tuple[Any, Any, Any, Any],
) -> tuple[str, str, str, list[str], list[str], set[str], int | None]:
    _, _, _, _, characters = _character_space()
    if isinstance(rank_or_char, (int, np.integer)):
        rank = int(rank_or_char)
        app, sk, inv, acc = characters[rank]
    else:
        app, sk, inv, acc = rank_or_char
        rank = None
    skin, hair, coat = (str(v) for v in app)
    skill_list = [str(v) for v in sk]
    item_list = [str(v) for v in inv]
    acc_arr = np.asarray(acc)
    if acc_arr.size == len(ACCESSORIES) and np.issubdtype(acc_arr.dtype, np.integer):
        acc_set = {ACCESSORIES[i] for i, bit in enumerate(acc_arr.tolist()) if bit}
    else:
        acc_set = {str(v) for v in acc_arr.tolist()}
    return skin, hair, coat, skill_list, item_list, acc_set, rank


def svg_character(
    rank_or_char: int | np.integer | tuple[Any, Any, Any, Any],
    *,
    viewbox: str = "58 34 224 328",
    show_backdrop: bool = True,
    label: str | None = None,
) -> str:
    """Render a standalone SVG adventurer from a global rank or decoded 4-tuple via Jinja2."""
    skin, hair, coat, skill_list, item_list, acc_set, rank = _decode_traits(
        rank_or_char
    )
    if label is None:
        prefix = f"Adventurer #{rank}: " if rank is not None else "Adventurer: "
        acc_desc = ", ".join(sorted(acc_set)) if acc_set else "no accessories"
        label = (
            f"{prefix}{skin} skin, {hair} hair, {coat} coat, "
            f"skills {', '.join(skill_list)}, {acc_desc}"
        )
    template = _ENV.get_template("character.svg.j2")
    return template.render(
        viewbox=viewbox,
        show_backdrop=show_backdrop,
        label=label,
        skin_fill=SKIN_HEX[skin],
        hair=hair,
        coat_fill=COAT_HEX[coat],
        skill_icons=[ICON_MARKUP[s] for s in skill_list],
        item_icons=[ICON_MARKUP[it] for it in item_list],
        accessories=acc_set,
    )


def svg_character_trio(ranks: Sequence[int] = (1200, 11_945, 25_055)) -> str:
    """Render three compact side-by-side adventurers inside one flat SVG for the homepage card."""
    w, h = 420, 220
    tile_w = 132.0
    scale = 0.541
    xs = [12.0, 144.0, 276.0]
    parts = [
        (
            f'<svg viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="Three adventurers sampled across accessory counts" '
            f'xmlns="http://www.w3.org/2000/svg">'
        )
    ]
    for x, rk in zip(xs, ranks[:3]):
        raw = svg_character(int(rk), viewbox="48 26 244 342", show_backdrop=True)
        inner = raw[raw.index(">") + 1 : raw.rindex("</svg>")]
        tx = x - 48.0 * scale
        ty = 6.0 - 26.0 * scale
        parts.append(f'<g transform="translate({tx:.2f} {ty:.2f}) scale({scale})">')
        parts.append(inner)
        parts.append("</g>")
        parts.append(
            f'<text x="{x + tile_w / 2:.1f}" y="208" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="12" '
            f'font-weight="700" fill="#334155">#{int(rk)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_character_grid(
    ranks: Sequence[int] | np.ndarray,
    *,
    cols: int = 6,
    row_labels: Sequence[str] | None = None,
    col_headers: Sequence[str] | None = None,
    grid_id: str | None = None,
) -> str:
    """Render a tight mosaic grid of mini adventurer SVGs showing only avatars and global IDs."""
    _, _, _, _, characters = _character_space()
    rank_list = [int(r) for r in ranks]
    dims = characters.dims
    has_rows = row_labels is not None

    grid_cls = (
        "combin-char-grid combin-char-grid--labeled" if has_rows else "combin-char-grid"
    )
    id_attr = f' id="{grid_id}"' if grid_id else ""
    parts = [f'<div{id_attr} class="{grid_cls}" style="--char-cols: {cols};">']

    if col_headers is not None:
        if has_rows:
            parts.append('<div class="combin-char-colhead"></div>')
        for hdr in col_headers:
            parts.append(f'<div class="combin-char-colhead">{hdr}</div>')

    for idx, rk in enumerate(rank_list):
        if has_rows and idx % cols == 0:
            row_idx = idx // cols
            rlbl = row_labels[row_idx] if row_idx < len(row_labels) else ""
            parts.append(f'<div class="combin-char-rowhead">{rlbl}</div>')
        skin, hair, coat, skill_list, item_list, acc_set, _ = _decode_traits(rk)
        sub = product_unrank(rk, dims=dims, order="lex")
        tup = "-".join(str(int(v)) for v in sub)
        acc_text = ", ".join(sorted(acc_set)) if acc_set else "none"
        tooltip = (
            f"Rank #{rk} ({tup}) | {skin}, {hair}, {coat} | "
            f"skills: {', '.join(skill_list)} | belt: {', '.join(item_list)} | "
            f"accessories ({len(acc_set)}): {acc_text}"
        )
        avatar = svg_character(rk, viewbox="58 34 224 328", show_backdrop=True)
        parts.append(
            f'<div class="combin-char-tile" title="{tooltip}">'
            f"{avatar}"
            f'<span class="combin-char-id">#{rk}</span>'
            f"</div>"
        )

    parts.append("</div>")
    return "".join(parts)
