"""Generate README.md and the shared hero header from docs/index.md, docs/sets/index.md, and package metadata."""

from __future__ import annotations

import gzip
import pathlib
import re
import textwrap
import tomllib
from urllib.parse import quote

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_INDEX = ROOT / "docs" / "index.md"
ATTRIBUTION_HTML = ROOT / "docs" / "_includes" / "attribution.html"
SETS_INDEX = ROOT / "docs" / "sets" / "index.md"
PYPROJECT = ROOT / "pyproject.toml"
WASM_CANDIDATES = (
    ROOT / "packages" / "combin" / "wasm" / "combin_wasm_bg.wasm",
    ROOT / "docs" / "assets" / "combin" / "wasm" / "combin_wasm_bg.wasm",
)
README_PATH = ROOT / "README.md"
DOCS_BASE = "https://peekxc.github.io/combin"
REPO_URL = "https://github.com/peekxc/combin"
SHIELDS = "https://img.shields.io"
TAGLINE = "Fast combinatorial iterators and sequences, backed by Rust."


def _load_metadata() -> tuple[str, str]:
    """Return `(version, python_range)` from `pyproject.toml`."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    proj = data["project"]
    version = str(proj["version"])
    py_vers = sorted(
        tuple(int(part) for part in m.group(1).split("."))
        for c in proj.get("classifiers", [])
        if (m := re.search(r"Programming Language :: Python :: (\d+\.\d+)$", c))
    )
    py_range = (
        f"{py_vers[0][0]}.{py_vers[0][1]}--{py_vers[-1][0]}.{py_vers[-1][1]}"
        if len(py_vers) >= 2
        else "3.12+"
    )
    return version, py_range


def _wasm_gzip_label() -> str | None:
    """Measure the gzipped WebAssembly binary size in KB if built."""
    for path in WASM_CANDIDATES:
        if path.exists():
            gz_bytes = len(gzip.compress(path.read_bytes(), compresslevel=9))
            return f"{gz_bytes / 1024:.1f} KB gzip"
    return None


def _rewrite_doc_links(text: str, prefix: str = "") -> str:
    """Convert relative Markdown links into absolute GitHub Pages URLs."""

    def _replace(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        path_part, _, anchor = target.partition("#")
        joined = pathlib.PurePosixPath(prefix, path_part)
        parts: list[str] = []
        for part in joined.parts:
            if part in ("", "."):
                continue
            if part == ".." and parts:
                parts.pop()
            else:
                parts.append(part)
        rel = "/".join(parts)
        if rel.endswith("index.md"):
            rel = rel[: -len("index.md")]
        elif rel.endswith(".md"):
            rel = rel[: -len(".md")] + "/"
        url = f"{DOCS_BASE}/{rel}"
        if anchor:
            url = f"{url}#{anchor}"
        return f"[{label}]({url})"

    return re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", _replace, text)


def _extract_tabs(block: str) -> dict[str, str]:
    """Extract `=== "Title"` content tab bodies (dedented) from a Markdown slice."""
    tabs: dict[str, str] = {}
    padded = block if block.endswith("\n") else block + "\n"
    pattern = re.compile(r'^=== "([^"]+)"\n((?:(?:    .*|[ \t]*)\n)*)', re.MULTILINE)
    for m in pattern.finditer(padded):
        tabs[m.group(1)] = textwrap.dedent(m.group(2)).strip()
    return tabs


def _strip_markdown_exec(code_md: str) -> str:
    """Convert `markdown-exec` code fence headers into standard GitHub fences."""
    return re.sub(r"^```(\w+)[ \t]+[^\n]*$", r"```\1", code_md, flags=re.MULTILINE)


def _parse_docs_index() -> dict[str, object]:
    """Extract prose, install tabs, quickstart tabs, footnotes, and AIA link from docs/index.md."""
    raw = DOCS_INDEX.read_text(encoding="utf-8")
    body = re.sub(r"^---\n.*?\n---\n+", "", raw, flags=re.DOTALL)
    clean_body = re.sub(r'^--8<--\s+"[^"]+"\n*', "", body, flags=re.MULTILINE)

    p1_match = re.search(
        r'(?:render_docs_header\(\)\)\n+```|^# `combin`)\n+(.*?)\n+=== "Families"',
        clean_body,
        re.DOTALL | re.MULTILINE,
    )
    p1 = _rewrite_doc_links(p1_match.group(1).strip()) if p1_match else ""

    p2_match = re.search(
        r'## Design\n+(.*?)(?:\n+<div class="grid cards"|\n+## Authorship & Attribution|\n+\[\^1\]:)',
        clean_body,
        re.DOTALL,
    )
    p2 = _rewrite_doc_links(p2_match.group(1).strip()) if p2_match else ""

    qs_match = re.search(
        r"## Quickstart\n+(.*?)(?:\n+## Design|\n+## Authorship & Attribution|\n+\[\^1\]:)",
        clean_body,
        re.DOTALL,
    )
    qs_block = qs_match.group(1) if qs_match else ""
    all_tabs = _extract_tabs(qs_block)

    install_keys = ("pip", "uv", "npm (WASM)", "Rust", "From source")
    install_tabs = {
        k: _strip_markdown_exec(all_tabs[k]) for k in install_keys if k in all_tabs
    }
    family_tabs = {
        k: _strip_markdown_exec(v) for k, v in all_tabs.items() if k not in install_keys
    }

    aia_source = body
    if ATTRIBUTION_HTML.exists():
        aia_source = ATTRIBUTION_HTML.read_text(encoding="utf-8")
    aia_match = re.search(r'<a[^>]+href="([^"]+)"[^>]*>(AIA[^<]+)</a>', aia_source)
    aia = (aia_match.group(2).strip(), aia_match.group(1)) if aia_match else None

    footnotes = re.findall(r"^\[\^\d+\]:.*$", clean_body, re.MULTILINE)
    return {
        "p1": p1,
        "p2": p2,
        "install_tabs": install_tabs,
        "family_tabs": family_tabs,
        "aia": aia,
        "footnotes": footnotes,
    }


def _extract_families_table() -> str:
    """Extract the Families and Extensions table from `docs/sets/index.md`."""
    raw = SETS_INDEX.read_text(encoding="utf-8")
    m = re.search(r"(\| Category \| Page \|.*\n(?:\|.*\n?)+)", raw)
    if not m:
        return ""
    table = m.group(1).strip()
    return _rewrite_doc_links(table, prefix="sets")


def _badge_items(
    version: str, py_range: str, wasm_label: str | None
) -> list[tuple[str, str, str]]:
    """Return `(href, img_src, alt)` tuples for single-color icon+value `flat-square` badges."""
    ci_badge = (
        f"{SHIELDS}/github/actions/workflow/status/peekxc/combin/ci.yml"
        "?branch=main&style=flat-square&logo=githubactions&logoColor=white&label="
    )
    docs_badge = (
        f"{SHIELDS}/github/actions/workflow/status/peekxc/combin/docs.yml"
        "?branch=main&style=flat-square&logo=zensical&logoColor=white&label="
    )
    ver_badge = (
        f"{SHIELDS}/badge/-v{quote(version)}-ea580c"
        "?style=flat-square&logo=pypi&logoColor=white"
    )
    py_badge = (
        f"{SHIELDS}/badge/-{quote(py_range)}-3776ab"
        "?style=flat-square&logo=python&logoColor=white"
    )
    rust_badge = (
        f"{SHIELDS}/badge/-combin--core-dea584"
        "?style=flat-square&logo=rust&logoColor=black"
    )
    lic_badge = (
        f"{SHIELDS}/badge/-Apache--2.0-16a34a"
        "?style=flat-square&logo=apache&logoColor=white"
    )

    items: list[tuple[str, str, str]] = [
        (f"{REPO_URL}/actions/workflows/ci.yml", ci_badge, "CI"),
        (f"{REPO_URL}/actions/workflows/docs.yml", docs_badge, "Docs"),
        (f"{REPO_URL}/releases", ver_badge, f"Version {version}"),
        (
            f"{REPO_URL}/blob/main/pyproject.toml",
            py_badge,
            f"Python {py_range.replace('--', '-')}",
        ),
        (f"{REPO_URL}/tree/main/crates/combin-core", rust_badge, "Rust combin-core"),
    ]
    if wasm_label:
        wasm_badge = (
            f"{SHIELDS}/badge/-{quote(wasm_label)}-654ff0"
            "?style=flat-square&logo=webassembly&logoColor=white"
        )
        items.append((f"{DOCS_BASE}/playground/", wasm_badge, f"WASM {wasm_label}"))
    items.append((f"{REPO_URL}/blob/main/LICENSE", lic_badge, "Apache-2.0 License"))
    return items


def _build_badges(
    version: str,
    py_range: str,
    wasm_label: str | None,
    *,
    class_attr: str = "",
) -> str:
    """Render the badge row as centered HTML `<p>` markup."""
    items = _badge_items(version, py_range, wasm_label)
    cls = f' class="{class_attr}"' if class_attr else ""
    lines = [f"<p{cls}>"]
    for href, src, alt in items:
        lines.append(f'  <a href="{href}"><img src="{src}" alt="{alt}"></a>')
    lines.append("</p>")
    return "\n".join(lines)


def render_docs_header() -> str:
    """Render the centered hero title, italicized tagline, and badges for `docs/index.md`."""
    version, py_range = _load_metadata()
    wasm_label = _wasm_gzip_label()
    badges = _build_badges(
        version, py_range, wasm_label, class_attr="combin-hero-badges"
    )
    return "\n".join(
        [
            '<div class="combin-hero-header">',
            "  <h1><code>combin</code></h1>",
            f'  <p class="combin-hero-tagline"><em>{TAGLINE}</em></p>',
            badges,
            "</div>",
        ]
    )


def _build_install_section(install_tabs: dict[str, str]) -> str:
    """Format install commands from `docs/index.md` into one clean fenced block."""
    cmds: list[str] = []
    labels = {
        "pip": "# Python (pip)",
        "uv": "# Python (uv)",
        "npm (WASM)": "# JavaScript / TypeScript (WASM)",
        "Rust": "# Rust core crate",
        "From source": "# Build Python extension from source",
    }
    for key, comment in labels.items():
        if key in install_tabs:
            inner = re.sub(r"^```bash\n|\n```$", "", install_tabs[key]).strip()
            cmds.append(f"{comment}\n{inner}")
    return "```bash\n" + "\n\n".join(cmds) + "\n```"


def render_readme() -> str:
    """Render the complete GitHub/PyPI-compatible `README.md`."""
    version, py_range = _load_metadata()
    wasm_label = _wasm_gzip_label()
    parsed = _parse_docs_index()
    badges = _build_badges(version, py_range, wasm_label)
    install_md = _build_install_section(parsed["install_tabs"])  # type: ignore[arg-type]
    family_tabs: dict[str, str] = parsed["family_tabs"]  # type: ignore[assignment]
    primary_code = family_tabs.get("Combinations", "")
    other_families = [
        f"### {name}\n\n{code}"
        for name, code in family_tabs.items()
        if name != "Combinations"
    ]
    more_details = (
        "<details>\n"
        "<summary>More families (Products, Subsets, Permutations, Partitions, "
        "Balanced Sequences, Compositions)</summary>\n\n"
        + "\n\n".join(other_families)
        + "\n\n</details>"
    )
    table_md = _extract_families_table()
    footnotes_md = "\n".join(parsed["footnotes"])  # type: ignore[arg-type]
    aia = parsed["aia"]
    aia_md = (
        f"\n<sub>AI attribution: [{aia[0]}]({aia[1]})</sub>\n"
        if isinstance(aia, tuple)
        else ""
    )

    return "\n".join(
        [
            "<!-- Generated from docs/index.md and docs/sets/index.md via `just readme`. -->",
            "",
            '<div align="center">',
            "",
            "# `combin`",
            "",
            f"*{TAGLINE}*",
            "",
            badges,
            "",
            "<p>",
            f'  <a href="{DOCS_BASE}/">Documentation</a> ·',
            f'  <a href="{DOCS_BASE}/sets/">Indexed Families</a> ·',
            f'  <a href="{DOCS_BASE}/playground/">WASM Playground</a> ·',
            f'  <a href="{DOCS_BASE}/applications/character_creator/">Live RPG Demos</a> ·',
            f'  <a href="{DOCS_BASE}/api/combinations/">API Reference</a> ·',
            f'  <a href="{DOCS_BASE}/glossary/">Glossary</a>',
            "</p>",
            "",
            "</div>",
            "",
            str(parsed["p1"]),
            "",
            str(parsed["p2"]),
            "",
            "## Installation",
            "",
            install_md,
            "",
            "## Quickstart",
            "",
            primary_code,
            "",
            more_details,
            "",
            "## Indexed Families & Extensions",
            "",
            table_md,
            "",
            footnotes_md,
            aia_md.rstrip("\n"),
            "",
        ]
    )


def main() -> None:
    """Write the generated `README.md` to the repository root."""
    content = render_readme()
    README_PATH.write_text(content, encoding="utf-8")
    print(f"Wrote {README_PATH.relative_to(ROOT)} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
