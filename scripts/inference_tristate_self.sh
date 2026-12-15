#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then PYTHON="$ROOT/.venv/bin/python"; fi
args=(--suite tristate --backend self)
model=${MODEL_PATH:-${MODEL:-${MODEL_NAME:-}}}
if [[ -n "$model" ]]; then args+=(--model "$model"); fi
split=${SPLIT:-${MODEL_NAME:-${model##*/}}}
if [[ -n "$split" ]]; then args+=(--split "$split"); fi
if [[ -n "${GPU:-}" ]]; then export CUDA_VISIBLE_DEVICES="$GPU"; fi
if [[ -n "${METHODS:-}" ]]; then
    read -r -a methods <<< "$METHODS"
    args+=(--methods "${methods[@]}")
fi
if [[ -n "${OUTPUT_ROOT:-}" ]]; then args+=(--output "$OUTPUT_ROOT"); fi
if [[ "${OVERWRITE:-0}" == 1 ]]; then args+=(--overwrite); fi
args+=(--limit "${MAX_SAMPLES:-0}" --max_new_tokens "${MAX_TOKENS:-32}")
exec "${PYTHON:-python}" -m methods.batch "${args[@]}" "$@"
