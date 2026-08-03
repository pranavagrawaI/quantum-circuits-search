from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v0_dataset.io import ensure_dir, read_parquet
from v0_dataset.splits import apply_ranking_pair_split_mode


PAIR_FEATURES = [
    "delta_gate_count",
    "delta_two_qubit_count",
    "delta_depth",
]

JOINED_SCALAR_BASES = [
    "num_qubits",
    "gate_count",
    "depth",
    "single_qubit_count",
    "two_qubit_count",
    "dag_nodes",
    "dag_edges",
    "dag_density",
    "dag_in_degree_mean_norm",
    "dag_in_degree_max_norm",
    "dag_out_degree_mean_norm",
    "dag_out_degree_max_norm",
    "layer_width_mean_norm",
    "layer_width_max_norm",
    "path_depth_mean_norm",
    "path_depth_std_norm",
]


ARTIFACT_FILES = [
    "circuits.parquet",
    "ranking_pairs.parquet",
    "equivalence_pairs.parquet",
    "gold_subset.parquet",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train scalar leakage-audit baseline on V0 ranking pairs."
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/v0_q4_q9_jax_merged",
        help="Directory containing circuits.parquet and ranking_pairs.parquet.",
    )
    parser.add_argument(
        "--feature-set",
        choices=["pair", "joined", "all"],
        default="pair",
        help="pair uses only deltas already in ranking_pairs; joined derives scalar deltas from circuits.",
    )
    parser.add_argument(
        "--model",
        choices=["gbdt", "logreg"],
        default="gbdt",
        help="gbdt uses sklearn GradientBoostingClassifier; logreg uses scaled LogisticRegression.",
    )
    parser.add_argument(
        "--include-uncertain",
        action="store_true",
        help="Include non-accepted pairs. Default is accepted-only.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["pair", "q-holdout"],
        default="pair",
        help="pair uses ranking_pairs split; q-holdout trains q4-q7, validates q8, tests q9.",
    )
    parser.add_argument(
        "--output",
        default="",
        help=(
            "Optional metrics JSON path. Default: "
            "<artifact-root>/leakage_baseline_<feature-set>_<model>_metrics.json."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260307)
    return parser.parse_args()


def _artifact_row_counts(artifact_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for filename in ARTIFACT_FILES:
        counts[filename] = int(len(read_parquet(artifact_root / filename)))
    return counts


def _make_model(kind: str, seed: int):
    if kind == "gbdt":
        return GradientBoostingClassifier(random_state=seed)
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, solver="lbfgs"),
        )
    raise ValueError(f"Unsupported model: {kind}")


def _as_float(value: float) -> float | None:
    if np.isnan(value):
        return None
    return float(value)


def _metrics(df: pd.DataFrame, prob: np.ndarray) -> dict[str, Any]:
    y_true = df["label"].to_numpy(dtype=int)
    y_pred = (prob >= 0.5).astype(int)
    auroc = (
        float(roc_auc_score(y_true, prob))
        if len(y_true) > 0 and len(np.unique(y_true)) > 1
        else float("nan")
    )
    return {
        "pairs": int(len(df)),
        "positive_labels": int(y_true.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "auroc": _as_float(auroc),
    }


def _join_scalar_deltas(
    pairs: pd.DataFrame, circuits: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    meta = circuits[["circuit_id", *JOINED_SCALAR_BASES]].copy()
    merged = pairs.merge(
        meta.add_suffix("_i"),
        left_on="circuit_i_id",
        right_on="circuit_id_i",
        how="left",
    )
    merged = merged.merge(
        meta.add_suffix("_j"),
        left_on="circuit_j_id",
        right_on="circuit_id_j",
        how="left",
    )

    feature_cols: list[str] = []
    for base in JOINED_SCALAR_BASES:
        col = f"delta_{base}"
        merged[col] = merged[f"{base}_i"] - merged[f"{base}_j"]
        feature_cols.append(col)
    return merged, feature_cols


def _load_training_frame(
    artifact_root: Path, feature_set: str, accepted_only: bool, split_mode: str
) -> tuple[pd.DataFrame, list[str]]:
    pairs = read_parquet(artifact_root / "ranking_pairs.parquet")
    circuits = read_parquet(artifact_root / "circuits.parquet")

    df = pairs.copy()
    if accepted_only:
        df = df[df["status"] == "accepted"].copy()
    if df.empty:
        raise RuntimeError("No ranking pairs remain after filtering.")
    df = apply_ranking_pair_split_mode(df, split_mode)

    missing_pair = sorted(set(PAIR_FEATURES) - set(df.columns))
    if missing_pair:
        raise RuntimeError(f"ranking_pairs.parquet missing pair features: {missing_pair}")

    if feature_set == "pair":
        return df, list(PAIR_FEATURES)

    df, joined_features = _join_scalar_deltas(df, circuits)
    if feature_set == "joined":
        return df, joined_features
    if feature_set == "all":
        return df, list(dict.fromkeys([*PAIR_FEATURES, *joined_features]))
    raise ValueError(f"Unsupported feature set: {feature_set}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    artifact_root = Path(args.artifact_root)
    df, feature_cols = _load_training_frame(
        artifact_root=artifact_root,
        feature_set=args.feature_set,
        accepted_only=not args.include_uncertain,
        split_mode=args.split_mode,
    )
    artifact_row_counts = _artifact_row_counts(artifact_root)
    required = ["split", "num_qubits", "label", *feature_cols]
    df = df.dropna(subset=required).copy()

    train = df[df["split"] == "train"]
    if train.empty:
        raise RuntimeError("No train split rows found.")
    if train["label"].nunique() < 2:
        raise RuntimeError("Train split has only one label class.")

    model = _make_model(args.model, args.seed)
    model.fit(train[feature_cols].to_numpy(dtype=float), train["label"].to_numpy(dtype=int))

    results: dict[str, Any] = {
        "artifact_root": str(artifact_root),
        "artifact_row_counts": artifact_row_counts,
        "accepted_only": not args.include_uncertain,
        "split_mode": args.split_mode,
        "feature_set": args.feature_set,
        "feature_columns": feature_cols,
        "model": args.model,
        "train_pairs": int(len(train)),
        "by_split": {},
        "by_split_q": {},
    }

    for split in ["train", "val", "test"]:
        part = df[df["split"] == split]
        if part.empty:
            continue
        prob = model.predict_proba(part[feature_cols].to_numpy(dtype=float))[:, 1]
        results["by_split"][split] = _metrics(part, prob)

        by_q: dict[str, Any] = {}
        for num_qubits in sorted(part["num_qubits"].astype(int).unique()):
            q_part = part[part["num_qubits"].astype(int) == int(num_qubits)]
            q_prob = model.predict_proba(q_part[feature_cols].to_numpy(dtype=float))[:, 1]
            by_q[f"q{int(num_qubits)}"] = _metrics(q_part, q_prob)
        results["by_split_q"][split] = by_q

    output = (
        Path(args.output)
        if args.output
        else artifact_root
        / _default_output_name(args.split_mode, args.feature_set, args.model)
    )
    results["output"] = str(output)
    ensure_dir(output.parent)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    return results


def _default_output_name(split_mode: str, feature_set: str, model: str) -> str:
    prefix = "leakage_baseline" if split_mode == "pair" else f"leakage_baseline_{split_mode}"
    return f"{prefix}_{feature_set}_{model}_metrics.json"


def main() -> int:
    args = parse_args()
    results = run(args)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
