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
uv_extras=()
previous_arg=""
for argument in "$@"; do
  if [[ "$argument" == "--learner=neural" || ( "$previous_arg" == "--learner" && "$argument" == "neural" ) ]]; then
    uv_extras=(--extra neural)
  fi
  previous_arg="$argument"
done
if [[ ${#uv_extras[@]} -gt 0 ]]; then
  exec uv run "${uv_extras[@]}" sim "$@"
fi
exec uv run sim "$@"
