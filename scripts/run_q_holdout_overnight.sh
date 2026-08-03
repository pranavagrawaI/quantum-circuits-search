#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-artifacts/v0_q4_q9_jax_merged}"
OUT_ROOT="${OUT_ROOT:-$ARTIFACT_ROOT/model_runs_q_holdout_overnight}"
GRAPH_ROOT="$OUT_ROOT/graph_runs"
BASELINE_ROOT="$OUT_ROOT/baselines"
SEEDS="${SEEDS:-20260307 20260308 20260309}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
LAYERS="${LAYERS:-3}"
HEADS="${HEADS:-4}"
LR="${LR:-3e-4}"
RUN_PRIMARY="${RUN_PRIMARY:-0}"

mkdir -p "$GRAPH_ROOT" "$BASELINE_ROOT"
exec > >(tee -a "$OUT_ROOT/overnight.log") 2>&1

echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "artifact_root=$ARTIFACT_ROOT"
echo "out_root=$OUT_ROOT"

"$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not visible; aborting overnight graph runs.")
print(torch.cuda.get_device_name(0))
PY

run_baseline() {
  local feature_set="$1"
  local output="$BASELINE_ROOT/leakage_q_holdout_${feature_set}_gbdt.json"
  if [[ -f "$output" ]]; then
    echo "skip baseline feature_set=$feature_set output=$output"
    return
  fi
  "$PYTHON" scripts/train_leakage_baseline.py \
    --artifact-root "$ARTIFACT_ROOT" \
    --split-mode q-holdout \
    --feature-set "$feature_set" \
    --model gbdt \
    --output "$output"
}

is_completed() {
  local run_dir="$1"
  [[ -f "$run_dir/run_manifest.json" ]] || return 1
  "$PYTHON" - "$run_dir/run_manifest.json" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    raise SystemExit(0 if json.load(f).get("status") == "completed" else 1)
PY
}

run_graph() {
  local name="$1"
  local ablation="$2"
  local seed="$3"
  local epochs="$4"
  local lr="$5"
  local shuffle_seed="${6:--1}"
  local run_dir="$GRAPH_ROOT/${name}_seed${seed}"
  local resume="none"

  if is_completed "$run_dir"; then
    echo "skip completed graph run $run_dir"
    return
  fi
  if [[ -f "$run_dir/checkpoints/last.pt" ]]; then
    resume="auto"
  fi

  "$PYTHON" scripts/train_graph_ranker.py \
    --artifact-root "$ARTIFACT_ROOT" \
    --run-dir "$run_dir" \
    --resume "$resume" \
    --split-mode q-holdout \
    --ablation "$ablation" \
    --device cuda \
    --epochs "$epochs" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    --hidden-dim "$HIDDEN_DIM" \
    --layers "$LAYERS" \
    --heads "$HEADS" \
    --lr "$lr" \
    --seed "$seed" \
    --shuffle-train-labels-seed "$shuffle_seed" \
    --amp
}

echo "== scalar q-holdout baselines =="
run_baseline pair
run_baseline joined

echo "== no-learning control =="
run_graph no_learning_a0 a0 20260307 1 0 -1

if [[ "$RUN_PRIMARY" == "1" ]]; then
  echo "== primary A2 q-holdout =="
  for seed in $SEEDS; do
    run_graph primary_a2 a2 "$seed" "$EPOCHS" "$LR" -1
  done
fi

echo "== A0 q-holdout controls =="
for seed in $SEEDS; do
  run_graph control_a0 a0 "$seed" "$EPOCHS" "$LR" -1
done

echo "== A2 shuffled-label q-holdout controls =="
for seed in $SEEDS; do
  run_graph shuffled_a2 a2 "$seed" "$EPOCHS" "$LR" "$seed"
done

echo "== summaries =="
"$PYTHON" scripts/summarize_graph_runs.py "$GRAPH_ROOT" \
  --output-csv "$OUT_ROOT/graph_summary.csv" \
  --aggregate-csv "$OUT_ROOT/graph_summary_aggregate.csv" \
  --output-md "$OUT_ROOT/graph_summary.md"

echo "completed_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
