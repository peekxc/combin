"""SVG diagram generator for the combin-hash MPHF peeling algorithm."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def svg_mphf_peeling(keys: list[int] | NDArray[np.uint64], mphf: Any) -> str:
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
            f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-label="Acyclic 2-graph vertex table and key edges for an MPHF" '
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

    vx = [pad_l + v * col_w + col_w // 2 for v in range(m)]
    key_step = (width - 2 * pad_l) / max(1, n)
    kx = [int(pad_l + i * key_step + key_step / 2) for i in range(n)]

    stroke_palette = ["#f97316", "#0284c7", "#16a34a", "#9333ea", "#dc2626", "#ca8a04"]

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
