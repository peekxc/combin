set shell := ["sh", "-euc"]
set windows-shell := ["bash", "-euc"]
set positional-arguments
set ignore-comments

proj_dir := env("UV_PROJECT", justfile_dir())
venv := env("UV_PROJECT_ENVIRONMENT", proj_dir / ".venv")
venv_bin := if os_family() == "windows" { venv / "Scripts" } else { venv / "bin" }
path_sep := if os_family() == "windows" { ";" } else { ":" }
lock_flag := if path_exists(proj_dir / "uv.lock") == "true" { "--frozen" } else { "" }
export VIRTUAL_ENV := venv
export UV_TOOL_DIR := env("UV_TOOL_DIR", if os_family() == "windows" { env("TEMP", ".") / "uv-tools" } else { "/tmp/uv-tools" })
export PYTHONPATH := proj_dir / "src" + path_sep + proj_dir
export PATH := venv_bin + path_sep + env("PATH")

src := "src"

# Run every quality gate (Rust + Python).
check: rust-check lint types imports complexity clones test


## 4-tier uv tool execution cascade (.venv -> PATH -> offline cache -> remote cache)
[no-exit-message]
probe tool *args:
    # Tier 1: Local .venv (Pinned project version)
    # Tier 2: Container system PATH
    # Tier 3: Isolated local tool cache (offline)
    # Tier 4: Remote tool cache fallback
    @if command -v "$1" >/dev/null 2>&1; then \
        "$@"; \
    elif uv tool run --offline "$1" --version >/dev/null 2>&1; then \
        uv tool run --offline "$@"; \
    else \
        uv tool run "$@"; \
    fi

# Linting
lint:
    just probe ruff check .
    just probe ruff format --check .

# Auto-format Rust and Python sources
format:
    cargo fmt --all
    just probe ruff check --fix .
    just probe ruff format .

# Type-checking
types:
    just probe pyrefly check

# Acyclic module dependency check (configured in pyproject.toml)
imports:
    @out=$(just probe lint-imports 2>&1) || { printf '%s\n' "$out" | tail -n +12; exit 1; }; \
    printf '%s\n' "$out" | tail -n +12

# "Cognitive" complexity
complexity:
    just probe complexipy {{src}} --sort desc --failed --cache-dir .cache/complexipy

# Semantic clone detection (https://jscpd.dev/)
clones:
    cpd {{src}} --ignore-literals --ignore-identifiers --max-gap-lines 1 --reporters ai

# Raw sizes are important
size:
    @out=$(just probe radon raw {{src}} --summary 2>&1) || { printf '%s\n' "$out"; exit 1; }; \
    printf '%s\n' "$out" | tail -n 12

# Tests inherit settings from pyproject.toml
test *args:
    just probe pytest "$@"

# Coverage inherits settings from pyproject.toml
coverage:
    just probe coverage run -m pytest
    just probe coverage report --show-missing --skip-covered

# Mutation testing (slow; not part of `check`).
mutate:
    just probe mutmut run
    just probe mutmut results

# Stage browser ES modules and WebAssembly binary into docs/assets/combin for interactive demos
docs-wasm: js-build
    rm -rf docs/assets/combin
    mkdir -p docs/assets/combin/dist docs/assets/combin/wasm
    cp packages/combin/dist/*.js docs/assets/combin/dist/
    cp packages/combin/wasm/combin_wasm.js packages/combin/wasm/combin_wasm_bg.wasm docs/assets/combin/wasm/

# Regenerate README.md programmatically from docs/index.md, docs/sets/index.md, and package metadata
readme:
    python3 scripts/build_readme.py

# Build the docs site statically (regenerating TypeDoc Markdown and WASM demo assets first)
docs: js-docs docs-wasm
    just probe zensical build --clean

in_container := if path_exists("/.dockerenv") == "true" { "true" } else if env("REMOTE_CONTAINERS", "") != "" { "true" } else if env("CODESPACES", "") != "" { "true" } else { "false" }
default_serve_addr := if in_container == "true" { "0.0.0.0:8000" } else { "localhost:8000" }

# Serve the docs with live reload (localhost:8000 locally; 0.0.0.0:8000 inside containers).
serve addr=default_serve_addr *args: docs-wasm
    @addr="$1"; shift; \
    if [ "${addr#0.0.0.0:}" != "$addr" ]; then \
        just probe zensical serve --dev-addr "$addr" --external-origin "http://localhost:${addr#0.0.0.0:}" "$@"; \
    else \
        just probe zensical serve --dev-addr "$addr" "$@"; \
    fi

# Build source and wheel distributions
build *args:
    uv build "$@"

# Install all the tools necessary for all of the above
setup:
    uv sync --all-groups

# Install runtime and test dependencies without dev/docs tooling (for CI test matrix)
setup-test:
    uv sync --no-dev --group test --no-install-project


## https://docs.gitlab.com/ci/jobs/job_logs/#create-custom-collapsible-sections
alias section_start := section-start
alias section_end := section-end

# Start a collapsed GitLab CI job log section
section-start name title="":
    @printf '\033[0Ksection_start:%d:%s[collapsed=true]\r\033[0K%s\n' "$(date +%s)" "$1" "${2:-$1}"

# End a GitLab CI job log section
section-end name:
    @printf '\033[0Ksection_end:%d:%s\r\033[0K\n' "$(date +%s)" "$1"

# Sync a dependency group (tools only, no project root install)
[no-exit-message]
sync-group group="dev":
    @if [ -z "$1" ] || [ ! -f "{{proj_dir}}/pyproject.toml" ]; then \
        echo "⚠️  uv_sync_group: Missing group name or pyproject.toml not found in {{proj_dir}}"; \
    else \
        echo "⚡ [uv] Syncing group: '$1' (tools only, no project root install)"; \
        uv sync {{lock_flag}} --no-install-project --inexact --group "$1" || true; \
    fi

# Sync the full project environment with a dependency group
[no-exit-message]
sync-project group="dev":
    @if [ -z "$1" ] || [ ! -f "{{proj_dir}}/pyproject.toml" ]; then \
        echo "⚠️  uv_sync_project_group: Missing group name or pyproject.toml not found in {{proj_dir}}"; \
    else \
        echo "⚡ [uv] Syncing full project environment with group: '$1'"; \
        uv sync {{lock_flag}} --inexact --group "$1" || true; \
    fi

## Project: combin
## Rust + PyO3 workspace recipes

# Run Rust formatting and Clippy lints
rust-lint:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings

# Run pure-Rust unit and invariant tests across all workspace crates
rust-test *args:
    cargo test -p combin-core -p combin-hash -p combin-conn "$@"

# Run all Rust checks (fmt, clippy, wasm32 target check, and unit/invariant tests)
rust-check: rust-lint rust-test
    cargo check -p combin-core -p combin-wasm --target wasm32-unknown-unknown

# Build and install the PyO3 extension module in-place for development
develop *args:
    just probe maturin develop --release "$@"

# Build the universal WebAssembly binary and wasm-bindgen JS/TS glue into packages/combin/wasm
wasm-build:
    cargo build -p combin-wasm --target wasm32-unknown-unknown --profile wasm-release
    wasm-bindgen --target web --out-dir packages/combin/wasm "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/wasm-release/combin_wasm.wasm"

# Install JavaScript/TypeScript tooling dependencies for packages/combin
js-setup:
    pnpm --dir packages/combin install --frozen-lockfile

# Type-check and compile the universal TypeScript npm package into packages/combin/dist
js-build: wasm-build
    @if [ -x packages/combin/node_modules/.bin/tsc ]; then \
        packages/combin/node_modules/.bin/tsc -p packages/combin/tsconfig.json; \
    else \
        tsc -p packages/combin/tsconfig.json; \
    fi

# Run the Node.js / WebAssembly invariant test suite
js-test: js-build
    node --test packages/combin/tests/*.test.mjs

# Generate TypeScript/WASM Markdown API reference snippets via TypeDoc
js-docs: wasm-build
    packages/combin/node_modules/.bin/typedoc --options packages/combin/typedoc.json
    node packages/combin/scripts/postprocess-docs.mjs

# Run all WebAssembly and TypeScript build, typecheck, docs, and test gates
wasm-check: js-test js-docs

## Release & distribution recipes

# Bump every package version across Python, Rust workspace, npm/WASM, lockfiles, and README (patch|minor|major|<X.Y.Z>)
bump part="patch":
    #!/usr/bin/env bash
    set -euo pipefail
    new_ver=$(uv run --no-project python - "$1" <<'PY'
    import json, pathlib, re, sys, tomllib

    part = sys.argv[1].strip()
    py_path = pathlib.Path("pyproject.toml")
    rs_path = pathlib.Path("Cargo.toml")
    js_path = pathlib.Path("packages/combin/package.json")
    init_path = pathlib.Path("src/combin/__init__.py")

    versions = {
        "pyproject.toml": tomllib.loads(py_path.read_text(encoding="utf-8"))["project"]["version"],
        "Cargo.toml": tomllib.loads(rs_path.read_text(encoding="utf-8"))["workspace"]["package"]["version"],
        "packages/combin/package.json": json.loads(js_path.read_text(encoding="utf-8"))["version"],
    }

    if part in ("major", "minor", "patch"):
        if len(set(versions.values())) != 1:
            sys.exit(
                f"Version mismatch across manifests: {versions}\n"
                "Run `just bump <X.Y.Z>` to align all manifests to an explicit version."
            )
        cur = versions["pyproject.toml"]
        m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", cur)
        if not m:
            sys.exit(f"Cannot bump non-X.Y.Z version {cur!r} by {part!r}; pass an explicit version.")
        major, minor, patch = (int(g) for g in m.groups())
        if part == "major":
            new_ver = f"{major + 1}.0.0"
        elif part == "minor":
            new_ver = f"{major}.{minor + 1}.0"
        else:
            new_ver = f"{major}.{minor}.{patch + 1}"
    else:
        new_ver = part.removeprefix("v")
        if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", new_ver):
            sys.exit(f"Invalid bump target {part!r}; expected 'major', 'minor', 'patch', or '<X.Y.Z>'.")

    def replace_one(path: pathlib.Path, pattern: str) -> None:
        text = path.read_text(encoding="utf-8")
        updated, count = re.subn(
            pattern,
            lambda match: f"{match.group(1)}{new_ver}{match.group(3)}",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        if count != 1:
            sys.exit(f"Failed to update version field in {path}")
        path.write_text(updated, encoding="utf-8")

    replace_one(py_path, r'(^\[project\]\n(?:(?!^\[).*\n)*?^version\s*=\s*")([^"]+)(")')
    replace_one(rs_path, r'(^\[workspace\.package\]\n(?:(?!^\[).*\n)*?^version\s*=\s*")([^"]+)(")')
    replace_one(js_path, r'(^\s*"version"\s*:\s*")([^"]+)(")')
    replace_one(init_path, r'(^\s*__version__\s*=\s*")([^"]+)(")')
    print(new_ver)
    PY
    )
    cargo update --workspace --offline
    uv lock --offline 2>/dev/null || uv lock
    just readme
    just version-check "$new_ver"
    echo "Bumped all packages to ${new_ver}"

# Verify package versions match across pyproject.toml, Cargo.toml, and packages/combin/package.json
version-check expected="":
    #!/usr/bin/env bash
    set -euo pipefail
    uv run --no-project python - "$1" <<'PY'
    import json, pathlib, sys, tomllib

    expected = sys.argv[1].removeprefix("v")
    py_ver = tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"]
    rs_ver = tomllib.loads(pathlib.Path("Cargo.toml").read_text())["workspace"]["package"]["version"]
    js_ver = json.loads(pathlib.Path("packages/combin/package.json").read_text())["version"]

    versions = {
        "pyproject.toml": py_ver,
        "Cargo.toml": rs_ver,
        "packages/combin/package.json": js_ver,
    }
    if len(set(versions.values())) != 1:
        sys.exit(f"Version mismatch across manifests: {versions}")
    if expected and py_ver != expected:
        sys.exit(f"Expected version {expected!r}, but manifests declare {py_ver!r}")
    print(f"All package manifests match version {py_ver}")
    PY

# Validate built wheel and sdist metadata with twine
dist-check dir="dist":
    #!/usr/bin/env bash
    set -euo pipefail
    shopt -s nullglob
    files=("$1"/*.whl "$1"/*.tar.gz)
    if [ "${#files[@]}" -eq 0 ]; then
        echo "Error: no .whl or .tar.gz distributions found in '$1'" >&2
        exit 1
    fi
    just probe twine check --strict "${files[@]}"

# Smoke-test a built wheel or sdist in an isolated environment (verifies installed package, not src/)
test-wheel artifact python="":
    #!/usr/bin/env bash
    set -euo pipefail
    unset VIRTUAL_ENV
    py_args=()
    if [ -n "${2:-}" ]; then
        py_args=(--python "$2")
    fi
    PYTHONPATH="" uv run --isolated --no-project ${py_args[@]+"${py_args[@]}"} --with "$1" --with pytest \
        python -c "import pathlib, combin, combin._core; p = pathlib.Path(combin.__file__).resolve(); src = pathlib.Path('src').resolve(); assert not p.is_relative_to(src), f'Loaded from source tree: {p}'; print(f'Verified artifact: {combin.__name__} {combin.__version__} ({p})')"
    PYTHONPATH="{{proj_dir}}" uv run --isolated --no-project ${py_args[@]+"${py_args[@]}"} --with "$1" --with pytest \
        pytest tests/unit

# Verify versions and git cleanliness, create annotated tag v<version>, and push to trigger GitHub Release
release version:
    #!/usr/bin/env bash
    set -euo pipefail
    ver="${1#v}"
    tag="v${ver}"
    just version-check "$ver"
    if [ -n "$(git status --porcelain)" ]; then
        echo "Error: working tree is not clean. Commit or stash changes before releasing." >&2
        exit 1
    fi
    if git rev-parse -q --verify "refs/tags/${tag}" >/dev/null; then
        echo "Error: tag ${tag} already exists locally." >&2
        exit 1
    fi
    git tag -a "$tag" -m "Release ${tag}"
    git push origin "$tag"
    echo "Pushed ${tag}. Monitor the GitHub Release workflow at https://github.com/peekxc/combin/actions/workflows/release.yml"

# Download and SHA256-verify wheels and sdist from a GitHub Release
download-release version dir="dist":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="${1#v}"
    tag="v${ver}"
    out="$2"
    mkdir -p "$out"
    if command -v gh >/dev/null 2>&1; then
        gh release download "$tag" --pattern '*.whl' --pattern '*.tar.gz' --pattern 'SHA256SUMS.txt' --dir "$out" --clobber
    else
        uv run --no-project python - "$tag" "$out" <<'PY'
    import json, pathlib, sys, urllib.request

    tag, out_dir = sys.argv[1], pathlib.Path(sys.argv[2])
    url = f"https://api.github.com/repos/peekxc/combin/releases/tags/{tag}"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "combin-justfile"})
    with urllib.request.urlopen(req) as resp:
        release = json.loads(resp.read().decode())
    assets = [
        a for a in release.get("assets", [])
        if a["name"].endswith((".whl", ".tar.gz")) or a["name"] == "SHA256SUMS.txt"
    ]
    if not assets:
        sys.exit(f"No release artifacts found for tag {tag}")
    for asset in assets:
        dest = out_dir / asset["name"]
        print(f"Downloading {asset['name']}...")
        urllib.request.urlretrieve(asset["browser_download_url"], dest)
    PY
    fi
    uv run --no-project python - "$out" <<'PY'
    import hashlib, pathlib, sys

    out_dir = pathlib.Path(sys.argv[1])
    sums_file = out_dir / "SHA256SUMS.txt"
    if not sums_file.exists():
        sys.exit(f"Missing {sums_file}")
    verified = set()
    for line in sums_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split(None, 1)
        name = name.lstrip("*")
        target = out_dir / name
        if not target.exists():
            sys.exit(f"Missing artifact listed in SHA256SUMS.txt: {name}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            sys.exit(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
        verified.add(name)
    present = {p.name for p in out_dir.iterdir() if p.suffix == ".whl" or p.name.endswith(".tar.gz")}
    if not verified or verified != present:
        sys.exit(f"SHA256SUMS.txt coverage mismatch: verified={sorted(verified)}, present={sorted(present)}")
    print(f"Verified SHA256 checksums for {len(verified)} artifacts in {sums_file}")
    PY

# Manually publish a GitHub Release to PyPI (or TestPyPI) via OIDC Trusted Publishing workflow
publish-pypi version target="pypi":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="${1#v}"
    tag="v${ver}"
    target="$2"
    case "$target" in
        pypi|testpypi) ;;
        *) echo "Error: target must be 'pypi' or 'testpypi' (got '${target}')" >&2; exit 1 ;;
    esac
    if command -v gh >/dev/null 2>&1; then
        gh workflow run publish-pypi.yml -f tag="$tag" -f target="$target"
        echo "Triggered publish-pypi.yml for ${tag} -> ${target}."
        echo "Track progress: https://github.com/peekxc/combin/actions/workflows/publish-pypi.yml"
    else
        echo "GitHub CLI (gh) is not installed." >&2
        echo "Either:" >&2
        echo "  1. Install gh ('brew install gh && gh auth login') and re-run: just publish-pypi ${ver} ${target}" >&2
        echo "  2. Dispatch manually in GitHub Actions: https://github.com/peekxc/combin/actions/workflows/publish-pypi.yml" >&2
        echo "  3. Publish locally from verified GitHub Release assets: just publish-pypi-local ${ver} ${target}" >&2
        exit 1
    fi

# Manually publish a GitHub Release to TestPyPI via OIDC Trusted Publishing workflow
publish-testpypi version:
    just publish-pypi "{{version}}" testpypi

# Download verified GitHub Release artifacts and publish directly via uv publish (requires UV_PUBLISH_TOKEN)
publish-pypi-local version target="pypi":
    #!/usr/bin/env bash
    set -euo pipefail
    ver="${1#v}"
    tag="v${ver}"
    target="$2"
    stage="dist/release-${tag}"
    rm -rf "$stage"
    just download-release "$ver" "$stage"
    just dist-check "$stage"
    case "$target" in
        pypi) uv publish "$stage"/*.whl "$stage"/*.tar.gz ;;
        testpypi) uv publish --publish-url https://test.pypi.org/legacy/ --check-url https://test.pypi.org/simple/ "$stage"/*.whl "$stage"/*.tar.gz ;;
        *) echo "Error: target must be 'pypi' or 'testpypi' (got '${target}')" >&2; exit 1 ;;
    esac
