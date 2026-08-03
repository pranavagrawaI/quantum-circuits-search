from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score


def binary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= 0.5).astype(np.int64)
    auroc = (
        float(roc_auc_score(labels, probs))
        if len(labels) > 0 and len(np.unique(labels)) > 1
        else None
    )
    return {
        "pairs": int(len(labels)),
        "positive_labels": int(labels.sum()) if len(labels) else 0,
        "accuracy": float(accuracy_score(labels, preds)) if len(labels) else None,
        "auroc": auroc,
    }


def metrics_by_split_and_q(
    frame: pd.DataFrame, probs: np.ndarray
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if len(frame) != len(probs):
        raise ValueError("Frame/probability length mismatch")
    tmp = frame[["split", "num_qubits", "label"]].copy()
    tmp["_prob"] = np.asarray(probs, dtype=np.float64)
    by_split: dict[str, Any] = {}
    by_split_q: dict[str, dict[str, Any]] = {}
    for split in ["train", "val", "test"]:
        part = tmp[tmp["split"] == split]
        if part.empty:
            continue
        by_split[split] = binary_metrics(
            part["label"].to_numpy(dtype=np.int64),
            part["_prob"].to_numpy(dtype=np.float64),
        )
        q_metrics: dict[str, Any] = {}
        for num_qubits in sorted(part["num_qubits"].astype(int).unique()):
            q_part = part[part["num_qubits"].astype(int) == int(num_qubits)]
            q_metrics[f"q{int(num_qubits)}"] = binary_metrics(
                q_part["label"].to_numpy(dtype=np.int64),
                q_part["_prob"].to_numpy(dtype=np.float64),
            )
        by_split_q[split] = q_metrics
    return by_split, by_split_q
