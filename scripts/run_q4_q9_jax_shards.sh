#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHONPATH="${ROOT}"
PYTHON_BIN="${ROOT}/.venv/bin/python"
CONFIGS=(
  "${ROOT}/shard_q4_q5_jax.json"
  "${ROOT}/shard_q6_jax.json"
  "${ROOT}/shard_q7_jax.json"
  "${ROOT}/shard_q8_jax.json"
  "${ROOT}/shard_q9_jax.json"
)

for config in "${CONFIGS[@]}"; do
  echo "[run_q4_q9_jax_shards] starting $(basename "${config}")"
  JAX_PLATFORMS=cuda PYTHONPATH="${PYTHONPATH}" "${PYTHON_BIN}" \
    "${ROOT}/scripts/build_v0_dataset.py" run-all --config-json "${config}"
done
