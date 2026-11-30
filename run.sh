#!/usr/bin/env bash
# Convenience launcher; all Python execution still goes through uv.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1 && [[ -x .tools/uv ]]; then
  export PATH="$PWD/.tools:$PATH"
  export UV_CACHE_DIR="$PWD/.tools/cache"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Install uv (https://docs.astral.sh/uv/getting-started/installation/), then rerun." >&2
  exit 1
fi
exec uv run sim "$@"
