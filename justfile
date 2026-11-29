set shell := ["sh", "-euc"]
set positional-arguments
set ignore-comments

proj_dir := env("UV_PROJECT", justfile_dir())
venv := env("UV_PROJECT_ENVIRONMENT", proj_dir / ".venv")
lock_flag := if path_exists(proj_dir / "uv.lock") == "true" { "--frozen" } else { "" }
export VIRTUAL_ENV := venv
export UV_TOOL_DIR := env("UV_TOOL_DIR", "/tmp/uv-tools")
export PYTHONPATH := proj_dir / "src:" + proj_dir
export PATH := venv / "bin:" + env("PATH")

src := "src"

# Run every quality gate (Rust + Python).
[default]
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

# Build the docs site statically
docs:
    just probe zensical build --clean

# Serve the docs with live reload.
serve:
    just probe zensical serve

# Build source and wheel distributions
build *args:
    uv build "$@"

# Install all the tools necessary for all of the above
setup:
    uv sync --all-groups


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

# Run pure-Rust unit and invariant tests in combin-core
rust-test *args:
    cargo test -p combin-core "$@"

# Run all Rust checks (fmt, clippy, and combin-core tests)
rust-check: rust-lint rust-test

# Build and install the PyO3 extension module in-place for development
develop *args:
    just probe maturin develop --release "$@"
