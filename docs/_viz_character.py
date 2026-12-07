"""Programmatic Jinja2 SVG renderer and compact mosaic grids for the RPG Character guide."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader

from examples.character import DecodedCharacter, RPGSpaces

_TEMPLATE_DIR = Path(__file__).resolve().parent / "_templates"
_ENV = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)), autoescape=False)


@lru_cache(maxsize=1)
def _rpg() -> RPGSpaces:
    return RPGSpaces()


def _render_hero(
    hero: DecodedCharacter,
    *,
    viewbox: str = "50 18 242 346",
    show_backdrop: bool = True,
    label: str | None = None,
) -> str:
    rpg = _rpg()
    cls = rpg.schema["classes"][hero.build.class_idx]
    skin_map = {item["id"]: item["hex"] for item in rpg.schema["skins"]}
    pigment_map = {item["id"]: item for item in rpg.schema["pigments"]}
    pri = pigment_map[hero.palette[0]]
    sec = pigment_map[hero.palette[1]]
    acc = pigment_map[hero.palette[2]]
    relics = set(hero.build.relic_ids)

    if label is None:
        relic_text = ", ".join(sorted(relics)) if relics else "no relics"
        label = (
            f"{cls['label']} #{hero.rank}: {hero.skin} skin, {hero.hair} hair, "
            f"{'/'.join(hero.palette)} palette, {relic_text}"
        )

    template = _ENV.get_template("character.svg.j2")
    return template.render(
        viewbox=viewbox,
        show_backdrop=show_backdrop,
        label=label,
        class_id=hero.build.class_id,
        class_color=cls["color"],
        class_bg=cls["bg"],
        skin_hex=skin_map[hero.skin],
        hair=hero.hair,
        pri_hex=pri["hex"],
        sec_hex=sec["hex"],
        sec_dark=sec["dark"],
        acc_hex=acc["hex"],
        relics=relics,
    )


def svg_character(
    char_rank: int | np.integer,
    *,
    viewbox: str = "50 18 242 346",
    show_backdrop: bool = True,
    label: str | None = None,
) -> str:
    """Render a standalone RPG hero SVG from a global character rank in `[0, 35424)`."""
    hero = _rpg().decode_character(int(char_rank))
    return _render_hero(hero, viewbox=viewbox, show_backdrop=show_backdrop, label=label)


def svg_character_trio(ranks: Sequence[int] = (1_420, 17_835, 31_980)) -> str:
    """Render three distinct RPG class heroes side-by-side for the homepage card."""
    w, h = 420, 220
    tile_w = 132.0
    scale = 0.515
    xs = [12.0, 144.0, 276.0]
    parts = [
        (
            f'<svg viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="Three RPG adventurers across classes and builds" '
            f'xmlns="http://www.w3.org/2000/svg">'
        )
    ]
    for x, rk in zip(xs, ranks[:3]):
        raw = svg_character(int(rk), viewbox="44 10 254 358", show_backdrop=True)
        inner = raw[raw.index(">") + 1 : raw.rindex("</svg>")]
        tx = x - 44.0 * scale
        ty = 6.0 - 10.0 * scale
        parts.append(f'<g transform="translate({tx:.2f} {ty:.2f}) scale({scale})">')
        parts.append(inner)
        parts.append("</g>")
        parts.append(
            f'<text x="{x + tile_w / 2:.1f}" y="208" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="12" '
            f'font-weight="700" fill="#334155">#{int(rk):,}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_encounter_preview(
    ranks: Sequence[int] = (1_420, 8_640, 17_835, 31_980),
    ap_split: Sequence[int] = (2, 1, 1, 2),
) -> str:
    """Render a 4-hero turn-order and AP allocation preview for the Encounter card."""
    w, h = 420, 220
    scale = 0.365
    tile_w = 254.0 * scale
    xs = [6.0, 110.5, 215.0, 319.5]
    parts = [
        (
            f'<svg viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="Four-hero tactical party turn order and action point split" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        (
            '<defs><marker id="enc-card-arr" viewBox="0 0 10 10" refX="7" refY="5" '
            'markerWidth="5" markerHeight="5" orient="auto">'
            '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#ea580c" /></marker></defs>'
        ),
    ]
    centers = [x + tile_w / 2.0 for x in xs]
    for idx in range(3):
        x1 = centers[idx] + 19.0
        x2 = centers[idx + 1] - 21.0
        parts.append(
            f'<line x1="{x1:.1f}" y1="18" x2="{x2:.1f}" y2="18" '
            f'stroke="#ea580c" stroke-width="2" marker-end="url(#enc-card-arr)" />'
        )
    for idx, (x, cx, rk, ap) in enumerate(
        zip(xs, centers, ranks[:4], ap_split[:4]), start=1
    ):
        parts.append(
            f'<rect x="{cx - 16:.1f}" y="7" width="32" height="22" rx="11" '
            f'fill="#fff7ed" stroke="#ea580c" stroke-width="1.4" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="22" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11.5" '
            f'font-weight="700" fill="#9a3412">#{idx}</text>'
        )
        raw = svg_character(int(rk), viewbox="44 10 254 358", show_backdrop=True)
        inner = raw[raw.index(">") + 1 : raw.rindex("</svg>")]
        tx = x - 44.0 * scale
        ty = 36.0 - 10.0 * scale
        parts.append(f'<g transform="translate({tx:.2f} {ty:.2f}) scale({scale})">')
        parts.append(inner)
        parts.append("</g>")
        parts.append(
            f'<rect x="{cx - 26:.1f}" y="182" width="52" height="22" rx="11" '
            f'fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.2" />'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="197" text-anchor="middle" '
            f'font-family="JetBrains Mono, monospace" font-size="11" '
            f'font-weight="700" fill="#0f766e">{int(ap)} AP</text>'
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
    """Render a compact static fallback mosaic grid of RPG hero SVGs."""
    rpg = _rpg()
    rank_list = [int(r) for r in ranks]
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
        hero = rpg.decode_character(rk)
        relics_txt = ", ".join(hero.build.relic_ids) if hero.build.relic_ids else "none"
        tooltip = (
            f"Hero #{rk:,} (build #{hero.build.rank}) | {hero.build.class_id} | "
            f"{hero.skin}, {hero.hair}, {'/'.join(hero.palette)} | "
            f"skills: {', '.join(hero.build.skill_ids)} | relics: {relics_txt}"
        )
        avatar = _render_hero(hero, viewbox="50 18 242 346", show_backdrop=True)
        parts.append(
            f'<div class="combin-char-tile" title="{tooltip}" data-char-rank="{rk}">'
            f"{avatar}"
            f'<span class="combin-char-id">#{rk:,}</span>'
            f"</div>"
        )

    parts.append("</div>")
    return "".join(parts)
