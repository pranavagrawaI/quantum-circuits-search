from __future__ import annotations

import pandas as pd


def apply_ranking_pair_split_mode(pairs: pd.DataFrame, split_mode: str) -> pd.DataFrame:
    if split_mode == "pair":
        return pairs.copy()
    if split_mode != "q-holdout":
        raise ValueError("split_mode must be 'pair' or 'q-holdout'")

    out = pairs[pairs["num_qubits"].astype(int).isin([4, 5, 6, 7, 8, 9])].copy()
    if out.empty:
        raise RuntimeError("q-holdout split has no accepted pairs")
    out["original_split"] = out["split"].astype(str)
    q = out["num_qubits"].astype(int)
    out.loc[q.isin([4, 5, 6, 7]), "split"] = "train"
    out.loc[q == 8, "split"] = "val"
    out.loc[q == 9, "split"] = "test"

    expected = {"train": {4, 5, 6, 7}, "val": {8}, "test": {9}}
    for split, qubits in expected.items():
        got = set(out[out["split"] == split]["num_qubits"].astype(int).unique())
        if got != qubits:
            raise RuntimeError(
                f"q-holdout {split} qubits mismatch: got {sorted(got)}, want {sorted(qubits)}"
            )
    if out[out["split"] == "train"]["label"].nunique() < 2:
        raise RuntimeError("q-holdout train split has only one label class")
    return out
