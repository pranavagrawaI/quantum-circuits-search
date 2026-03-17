from __future__ import annotations

import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from v0_dataset.circuit import build_circuit_rows, circuit_signature, parse_gate_list
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle, estimate_exp1_proxy
from v0_dataset.io import (
    ensure_dir,
    load_manifest,
    read_parquet,
    update_manifest,
    write_parquet,
)
from v0_dataset.pairs import (
    build_pairs_for_group,
    generate_mutation_rows_for_group,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_manifest(cfg: V0Config) -> None:
    ensure_dir(cfg.artifact_dir)
    payload = {
        "created_at": _utc_now(),
        "config": cfg.to_dict(),
        "stage_seeds": {
            "generate": cfg.stage_seed("generate"),
            "estimate": cfg.stage_seed("estimate"),
            "split": cfg.stage_seed("split"),
            "pairs": cfg.stage_seed("pairs"),
            "gold": cfg.stage_seed("gold"),
            "baseline": cfg.stage_seed("baseline"),
            "sampling": cfg.stage_seed("sampling"),
        },
        "stages": {},
    }
    update_manifest(cfg.manifest_path, payload)


def _ensure_circuit_defaults(circuits: pd.DataFrame) -> pd.DataFrame:
    circuits = circuits.copy()
    defaults: dict[str, Any] = {
        "origin_type": "generated",
        "parent_circuit_id": None,
        "mutation_op": None,
        "lineage_depth": 0,
    }
    for col, default in defaults.items():
        if col not in circuits.columns:
            circuits[col] = default
        else:
            circuits[col] = circuits[col].where(pd.notna(circuits[col]), default)
    return circuits


def _estimate_exp2_for_indices(
    circuits: pd.DataFrame, cfg: V0Config, indices: list[int] | None = None
) -> pd.DataFrame:
    circuits = circuits.copy()
    max_m = max(cfg.m_tiers)
    oracle = Exp2Oracle(
        base_seed=cfg.stage_seed("estimate"),
        max_m=max_m,
        sigma=cfg.gaussian_kernel_sigma,
    )

    for m in cfg.m_tiers:
        estimate_col = f"exp2_m{m}"
        stderr_col = f"exp2_stderr_m{m}"
        if estimate_col not in circuits.columns:
            circuits[estimate_col] = np.nan
        if stderr_col not in circuits.columns:
            circuits[stderr_col] = np.nan

    if indices is None:
        target_indices = list(circuits.index)
    else:
        target_indices = [int(idx) for idx in indices]

    for idx in target_indices:
        row = circuits.loc[idx]
        gate_list = parse_gate_list(row["gate_list_json"])
        circuit_id = str(row["circuit_id"])
        num_qubits = int(row["num_qubits"])
        for m in cfg.m_tiers:
            out = oracle.estimate_exp2(
                circuit_id=circuit_id,
                gate_list=gate_list,
                num_qubits=num_qubits,
                m=int(m),
            )
            circuits.at[idx, f"exp2_m{m}"] = float(out.estimate)
            circuits.at[idx, f"exp2_stderr_m{m}"] = float(out.stderr)

    circuits["exp2_primary"] = circuits[f"exp2_m{max_m}"]
    return circuits


def _seed_signatures_by_qubit(
    circuits: pd.DataFrame,
) -> dict[int, set[tuple[tuple[Any, ...], ...]]]:
    out: dict[int, set[tuple[tuple[Any, ...], ...]]] = {}
    for row in circuits[["num_qubits", "gate_list_json"]].to_dict("records"):
        qubit = int(row["num_qubits"])
        out.setdefault(qubit, set()).add(
            circuit_signature(parse_gate_list(row["gate_list_json"]))
        )
    return out


def run_generate_circuits(cfg: V0Config) -> pd.DataFrame:
    ensure_dir(cfg.artifact_dir)

    rows: list[dict[str, Any]] = []
    for qubit in cfg.active_qubits:
        seed = cfg.stage_seed("generate") + (qubit * 10000)
        rows.extend(
            build_circuit_rows(
                num_qubits=qubit,
                circuits_per_qubit=cfg.circuits_per_qubit,
                gate_count_min=cfg.gate_count_min,
                gate_count_max=cfg.gate_count_max,
                seed=seed,
            )
        )

    circuits = pd.DataFrame(rows)
    circuits = circuits.sort_values(["num_qubits", "circuit_id"]).reset_index(drop=True)
    write_parquet(circuits, cfg.circuits_path)

    per_qubit = {
        str(q): int((circuits["num_qubits"] == q).sum())
        for q in sorted(circuits["num_qubits"].unique())
    }
    update_manifest(
        cfg.manifest_path,
        {
            "stages": {
                "generate-circuits": {
                    "completed_at": _utc_now(),
                    "total_circuits": int(len(circuits)),
                    "per_qubit": per_qubit,
                }
            }
        },
    )
    return circuits


def run_estimate_exp2(cfg: V0Config) -> pd.DataFrame:
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    circuits = _estimate_exp2_for_indices(circuits, cfg=cfg)
    max_m = max(cfg.m_tiers)
    oracle = Exp2Oracle(
        base_seed=cfg.stage_seed("estimate"),
        max_m=max_m,
        sigma=cfg.gaussian_kernel_sigma,
    )
    write_parquet(circuits, cfg.circuits_path)

    per_qubit_schedule = {
        f"q{int(q)}": oracle.seed_schedule(int(q), max_m)
        for q in sorted(circuits["num_qubits"].unique().tolist())
    }

    update_manifest(
        cfg.manifest_path,
        {
            "stages": {
                "estimate-exp2": {
                    "completed_at": _utc_now(),
                    "m_tiers": list(cfg.m_tiers),
                    "gaussian_kernel_sigma": cfg.gaussian_kernel_sigma,
                    "seed_schedule": per_qubit_schedule,
                }
            }
        },
    )
    return circuits


def _stratified_split_indices(
    group_df: pd.DataFrame, cfg: V0Config, seed: int
) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}

    tmp = group_df.copy()
    tmp["gate_bin"] = ((tmp["gate_count"] - cfg.gate_count_min) // 4).astype(int)

    for _, sub in tmp.groupby("gate_bin"):
        idx = sub.index.to_numpy(copy=True)
        rng.shuffle(idx)

        n = len(idx)
        n_train = int(round(n * cfg.train_ratio))
        n_val = int(round(n * cfg.val_ratio))
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        n_test = n - n_train - n_val

        out["train"].extend(idx[:n_train].tolist())
        out["val"].extend(idx[n_train : n_train + n_val].tolist())
        out["test"].extend(idx[n_train + n_val : n_train + n_val + n_test].tolist())

    return out


def run_split(cfg: V0Config) -> pd.DataFrame:
    circuits = read_parquet(cfg.circuits_path)
    circuits["split"] = ""

    for qubit, sub in circuits.groupby("num_qubits"):
        split_idx = _stratified_split_indices(
            sub, cfg=cfg, seed=cfg.stage_seed("split") + int(qubit) * 211
        )
        circuits.loc[split_idx["train"], "split"] = "train"
        circuits.loc[split_idx["val"], "split"] = "val"
        circuits.loc[split_idx["test"], "split"] = "test"

    if (circuits["split"] == "").any():
        raise RuntimeError("Split assignment failed for some circuits")

    write_parquet(circuits, cfg.circuits_path)

    split_counts = circuits.groupby(["num_qubits", "split"]).size().to_dict()
    split_counts = {f"q{q}_{s}": int(v) for (q, s), v in split_counts.items()}

    update_manifest(
        cfg.manifest_path,
        {
            "stages": {
                "split": {
                    "completed_at": _utc_now(),
                    "ratios": {
                        "train": cfg.train_ratio,
                        "val": cfg.val_ratio,
                        "test": cfg.test_ratio,
                    },
                    "counts": split_counts,
                }
            }
        },
    )
    return circuits


def _pair_targets_by_group(
    circuits: pd.DataFrame, cfg: V0Config
) -> dict[tuple[str, int], int]:
    targets: dict[tuple[str, int], int] = {}
    total_circuits = max(1, int(len(circuits)))

    grouped = circuits.groupby(["split", "num_qubits"])
    raw = []
    for (split, qubit), grp in grouped:
        if len(grp) < 2:
            raw.append(((split, int(qubit)), 0.0))
        else:
            raw_target = cfg.target_accepted_pairs_total * (len(grp) / total_circuits)
            raw.append(((split, int(qubit)), raw_target))

    for key, value in raw:
        targets[key] = int(np.floor(value))

    remainder = cfg.target_accepted_pairs_total - sum(targets.values())
    order = sorted(raw, key=lambda x: x[1] - np.floor(x[1]), reverse=True)
    if not order:
        return targets

    i = 0
    stagnant_rounds = 0
    while remainder > 0:
        key, _ = order[i]
        eligible = (
            len(
                circuits[
                    (circuits["split"] == key[0]) & (circuits["num_qubits"] == key[1])
                ]
            )
            >= 2
        )
        if eligible:
            targets[key] += 1
            remainder -= 1
            stagnant_rounds = 0
        else:
            stagnant_rounds += 1

        i += 1
        if i == len(order):
            i = 0
        if stagnant_rounds >= len(order):
            break

    return targets


def run_build_pairs(cfg: V0Config) -> pd.DataFrame:
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    if not cfg.allow_mutation_of_mutation:
        circuits = circuits[circuits["origin_type"] != "mutation"].copy()
    if "split" not in circuits.columns or (circuits["split"] == "").all():
        raise RuntimeError(
            "Circuit split is missing. Run `split` stage before `build-pairs`."
        )

    targets = _pair_targets_by_group(circuits, cfg)
    if cfg.pair_mode == "matched_budget":
        seen_signatures = _seed_signatures_by_qubit(circuits)
        existing_ids = set(circuits["circuit_id"].astype(str).tolist())
        mutation_rows: list[dict[str, Any]] = []

        for (split, qubit), target in sorted(targets.items()):
            if int(target) <= 0:
                continue
            group_df = circuits[
                (circuits["split"] == split) & (circuits["num_qubits"] == qubit)
            ].copy()
            mutation_rows.extend(
                generate_mutation_rows_for_group(
                    group_df=group_df,
                    target_accepts=int(target),
                    cfg=cfg,
                    seed=cfg.stage_seed("pairs")
                    + (int(qubit) * 5000)
                    + {"train": 101, "val": 202, "test": 303}.get(str(split), 909),
                    seen_signatures_by_qubit=seen_signatures,
                    existing_ids=existing_ids,
                )
            )

        if mutation_rows:
            mutation_df = pd.DataFrame(mutation_rows)
            circuits = pd.concat([circuits, mutation_df], ignore_index=True)
            new_indices = list(range(len(circuits) - len(mutation_df), len(circuits)))
            circuits = _estimate_exp2_for_indices(circuits, cfg=cfg, indices=new_indices)
    write_parquet(
        circuits.sort_values(["num_qubits", "split", "circuit_id"]).reset_index(drop=True),
        cfg.circuits_path,
    )
    circuits = read_parquet(cfg.circuits_path)

    oracle = Exp2Oracle(
        base_seed=cfg.stage_seed("pairs"),
        max_m=max(cfg.m_tiers),
        sigma=cfg.gaussian_kernel_sigma,
    )

    pair_rows: list[dict[str, Any]] = []
    per_group_targets: dict[str, dict[str, int]] = {}
    per_group_accepted: dict[str, dict[str, int]] = {}
    per_group_underfill: dict[str, dict[str, int]] = {}
    total_underfill = 0
    for (split, qubit), target in sorted(targets.items()):
        group_df = circuits[
            (circuits["split"] == split) & (circuits["num_qubits"] == qubit)
        ].copy()
        result = build_pairs_for_group(
            group_df=group_df,
            cfg=cfg,
            oracle=oracle,
            target_accepts=int(target),
            seed=cfg.stage_seed("sampling")
            + (int(qubit) * 1000)
            + {"train": 11, "val": 22, "test": 33}.get(str(split), 99),
        )
        pair_rows.extend(result.rows)
        group_key = f"{split}_q{int(qubit)}"
        if result.target_source_counts:
            per_group_targets[group_key] = {
                str(k): int(v) for k, v in result.target_source_counts.items()
            }
            per_group_accepted[group_key] = {
                str(k): int(v) for k, v in result.accepted_source_counts.items()
            }
            per_group_underfill[group_key] = {
                str(k): int(v) for k, v in result.underfill_source_counts.items()
            }
            total_underfill += int(result.total_underfill)

    pairs = pd.DataFrame(pair_rows)
    if pairs.empty:
        pairs = pd.DataFrame(
            columns=[
                "pair_id",
                "split",
                "num_qubits",
                "circuit_i_id",
                "circuit_j_id",
                "label",
                "estimated_margin",
                "confidence_score",
                "sample_budget_used",
                "status",
                "seed_schedule_json",
                "ci_low",
                "ci_high",
                "pair_source",
                "budget_bucket",
                "anchor_circuit_id",
                "mutation_op",
                "delta_gate_count",
                "delta_two_qubit_count",
                "delta_depth",
            ]
        )

    write_parquet(pairs, cfg.pairs_path)

    accepted = int((pairs["status"] == "accepted").sum()) if not pairs.empty else 0
    uncertain = int((pairs["status"] == "uncertain").sum()) if not pairs.empty else 0
    unresolved_fraction = float(uncertain / max(1, accepted + uncertain))

    by_bucket = {}
    if not pairs.empty:
        g = pairs.groupby(["split", "num_qubits", "status"]).size()
        by_bucket = {f"{k[0]}_q{k[1]}_{k[2]}": int(v) for k, v in g.to_dict().items()}
    pair_source_counts = {}
    if not pairs.empty and "pair_source" in pairs.columns:
        pair_source_counts = {
            str(k): int(v) for k, v in pairs["pair_source"].value_counts().to_dict().items()
        }
    accepted_source_counts = {}
    if not pairs.empty and "pair_source" in pairs.columns:
        accepted_source_counts = {
            str(k): int(v)
            for k, v in pairs[pairs["status"] == "accepted"]["pair_source"]
            .value_counts()
            .to_dict()
            .items()
        }
    accepted_budget_counts = {}
    if not pairs.empty and "budget_bucket" in pairs.columns:
        accepted_budget_counts = {
            str(k): int(v)
            for k, v in pairs[pairs["status"] == "accepted"]["budget_bucket"]
            .value_counts()
            .to_dict()
            .items()
        }

    update_manifest(
        cfg.manifest_path,
        {
            "stages": {
                "build-pairs": {
                    "completed_at": _utc_now(),
                    "accepted_pairs": accepted,
                    "uncertain_pairs": uncertain,
                    "unresolved_fraction": unresolved_fraction,
                    "by_bucket": by_bucket,
                    "pair_mode": cfg.pair_mode,
                    "pair_source_counts": pair_source_counts,
                    "accepted_source_counts": accepted_source_counts,
                    "accepted_budget_counts": accepted_budget_counts,
                    "target_source_counts_by_group": per_group_targets,
                    "accepted_source_counts_by_group": per_group_accepted,
                    "underfill_source_counts_by_group": per_group_underfill,
                    "total_underfill": int(total_underfill),
                    "target_accepted_pairs_total": cfg.target_accepted_pairs_total,
                }
            }
        },
    )
    return pairs


def _select_gold_subset(circuits: pd.DataFrame, cfg: V0Config) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.stage_seed("gold"))
    out = []

    qubits = sorted(circuits["num_qubits"].unique().tolist())
    per_qubit = cfg.gold_subset_size // max(1, len(qubits))
    remainder = cfg.gold_subset_size % max(1, len(qubits))

    for idx, q in enumerate(qubits):
        take = per_qubit + (1 if idx < remainder else 0)
        sub = circuits[circuits["num_qubits"] == q]
        if sub.empty:
            continue
        take = min(take, len(sub))
        choices = sub.sample(
            n=take, replace=False, random_state=int(rng.integers(0, 2**31 - 1))
        )
        out.append(choices)

    if not out:
        return circuits.head(0).copy()
    return pd.concat(out, ignore_index=True)


def _pairwise_rank_agreement(
    values_a: np.ndarray, values_b: np.ndarray, margin: float
) -> tuple[int, int]:
    agree = 0
    total = 0
    for i, j in combinations(range(len(values_a)), 2):
        da = values_a[i] - values_a[j]
        db = values_b[i] - values_b[j]
        if abs(da) < margin or abs(db) < margin:
            continue
        total += 1
        if (da > 0 and db > 0) or (da < 0 and db < 0):
            agree += 1
    return agree, total


def run_gold_audit(cfg: V0Config) -> pd.DataFrame:
    circuits = read_parquet(cfg.circuits_path)
    if circuits.empty:
        raise RuntimeError("circuits.parquet is empty")

    max_tier = max(cfg.m_tiers)
    if f"exp2_m{max_tier}" not in circuits.columns:
        raise RuntimeError(
            "Exp2 estimates missing. Run `estimate-exp2` before `gold-audit`."
        )

    gold = _select_gold_subset(circuits, cfg)
    oracle = Exp2Oracle(
        base_seed=cfg.stage_seed("gold"),
        max_m=cfg.gold_m,
        sigma=cfg.gaussian_kernel_sigma,
    )

    rows = []
    for _, row in gold.iterrows():
        gate_list = parse_gate_list(row["gate_list_json"])
        circuit_id = str(row["circuit_id"])
        num_qubits = int(row["num_qubits"])

        rough = float(row[f"exp2_m{max_tier}"])
        high = oracle.estimate_exp2(
            circuit_id=circuit_id,
            gate_list=gate_list,
            num_qubits=num_qubits,
            m=cfg.gold_m,
        )

        exp1_value = None
        if cfg.compute_exp1_gold:
            exp1_value = float(
                estimate_exp1_proxy(
                    circuit=gate_list,
                    num_qubits=num_qubits,
                    m=cfg.gold_m,
                    seed=cfg.stage_seed("gold") + 999,
                    sigma=cfg.gaussian_kernel_sigma,
                )["estimate"]
            )

        rows.append(
            {
                "circuit_id": circuit_id,
                "split": row["split"],
                "num_qubits": num_qubits,
                f"exp2_m{max_tier}": rough,
                f"exp2_m{cfg.gold_m}": float(high.estimate),
                f"exp2_m{cfg.gold_m}_stderr": float(high.stderr),
                "exp1_optional": exp1_value,
            }
        )

    gold_df = pd.DataFrame(rows)
    write_parquet(gold_df, cfg.gold_path)

    rough_vals = gold_df[f"exp2_m{max_tier}"].to_numpy(dtype=float)
    high_vals = gold_df[f"exp2_m{cfg.gold_m}"].to_numpy(dtype=float)
    rho = (
        float(spearmanr(rough_vals, high_vals)[0]) if len(gold_df) > 1 else float("nan")
    )
    tau = (
        float(kendalltau(rough_vals, high_vals)[0])
        if len(gold_df) > 1
        else float("nan")
    )

    agree_total = 0
    pair_total = 0
    for _, sub in gold_df.groupby("num_qubits"):
        a, t = _pairwise_rank_agreement(
            sub[f"exp2_m{max_tier}"].to_numpy(dtype=float),
            sub[f"exp2_m{cfg.gold_m}"].to_numpy(dtype=float),
            margin=cfg.margin_floor,
        )
        agree_total += a
        pair_total += t
    pair_agreement = float(agree_total / pair_total) if pair_total > 0 else float("nan")

    manifest = load_manifest(cfg.manifest_path)
    build_pairs_stage = manifest.get("stages", {}).get("build-pairs", {})
    unresolved_fraction = None
    pair_source_counts: dict[str, int] | None = None
    accepted_source_counts: dict[str, int] | None = None
    accepted_budget_counts: dict[str, int] | None = None
    target_source_counts_by_group: dict[str, dict[str, int]] | None = None
    accepted_source_counts_by_group: dict[str, dict[str, int]] | None = None
    underfill_source_counts_by_group: dict[str, dict[str, int]] | None = None
    total_underfill = build_pairs_stage.get("total_underfill")
    if cfg.pairs_path.exists():
        pairs = read_parquet(cfg.pairs_path)
        if not pairs.empty:
            unresolved_fraction = float((pairs["status"] == "uncertain").mean())
            if "pair_source" in pairs.columns:
                pair_source_counts = {
                    str(k): int(v)
                    for k, v in pairs["pair_source"].value_counts().to_dict().items()
                }
                accepted_source_counts = {
                    str(k): int(v)
                    for k, v in pairs[pairs["status"] == "accepted"]["pair_source"]
                    .value_counts()
                    .to_dict()
                    .items()
                }
            if "budget_bucket" in pairs.columns:
                accepted_budget_counts = {
                    str(k): int(v)
                    for k, v in pairs[pairs["status"] == "accepted"]["budget_bucket"]
                    .value_counts()
                    .to_dict()
                    .items()
                }
    if build_pairs_stage:
        target_source_counts_by_group = build_pairs_stage.get("target_source_counts_by_group")
        accepted_source_counts_by_group = build_pairs_stage.get("accepted_source_counts_by_group")
        underfill_source_counts_by_group = build_pairs_stage.get("underfill_source_counts_by_group")

    lines = [
        "# V0 Label Stability Audit",
        "",
        "Controlled test: matched-budget mode asks whether structure predicts"
        " expressibility ranking once resource budget is held fixed.",
        "",
        f"Generated at: {_utc_now()}",
        f"Gold subset size: {len(gold_df)}",
        f"Rough budget (m): {max_tier}",
        f"High budget (m): {cfg.gold_m}",
        "",
        "## Rank Agreement",
        f"- Spearman(rho): {rho:.6f}" if not np.isnan(rho) else "- Spearman(rho): NaN",
        f"- Kendall(tau): {tau:.6f}" if not np.isnan(tau) else "- Kendall(tau): NaN",
        f"- Pairwise agreement (within qubit buckets): {pair_agreement:.6f}"
        if not np.isnan(pair_agreement)
        else "- Pairwise agreement (within qubit buckets): NaN",
        "",
    ]

    if unresolved_fraction is not None:
        lines.extend(
            [
                "## Pair Labeling",
                f"- Unresolved pair fraction: {unresolved_fraction:.6f}",
                "",
            ]
        )
    if pair_source_counts:
        lines.extend(["## Pair Sources"])
        for key, value in sorted(pair_source_counts.items()):
            lines.append(f"- {key}: {value}")
        lines.append("")
    if accepted_source_counts or accepted_budget_counts or total_underfill is not None:
        lines.extend(["## Hard-Mode Coverage"])
        if accepted_source_counts:
            for key, value in sorted(accepted_source_counts.items()):
                lines.append(f"- Accepted `{key}` pairs: {value}")
        if accepted_budget_counts:
            for key, value in sorted(accepted_budget_counts.items()):
                lines.append(f"- Accepted `{key}` budget bucket: {value}")
        if total_underfill is not None:
            lines.append(f"- Total underfill: {int(total_underfill)}")
        lines.append("")
    if target_source_counts_by_group or accepted_source_counts_by_group or underfill_source_counts_by_group:
        lines.extend(["## Per-Bucket Hard Targets"])
        for group_key in sorted((target_source_counts_by_group or {}).keys()):
            targets = (target_source_counts_by_group or {}).get(group_key, {})
            accepted_by_source = (accepted_source_counts_by_group or {}).get(group_key, {})
            underfill_by_source = (underfill_source_counts_by_group or {}).get(group_key, {})
            lines.append(f"- {group_key} targets: {targets}")
            lines.append(f"- {group_key} accepted: {accepted_by_source}")
            lines.append(f"- {group_key} underfill: {underfill_by_source}")
        lines.append("")

    with open(cfg.audit_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    gold_seed_schedule = {
        f"q{int(q)}": oracle.seed_schedule(int(q), cfg.gold_m)
        for q in sorted(gold_df["num_qubits"].unique().tolist())
    }

    update_manifest(
        cfg.manifest_path,
        {
            "stages": {
                "gold-audit": {
                    "completed_at": _utc_now(),
                    "gold_subset_size": int(len(gold_df)),
                    "spearman": rho,
                    "kendall": tau,
                    "pairwise_agreement": pair_agreement,
                    "unresolved_fraction": unresolved_fraction,
                    "pair_source_counts": pair_source_counts,
                    "accepted_source_counts": accepted_source_counts,
                    "accepted_budget_counts": accepted_budget_counts,
                    "target_source_counts_by_group": target_source_counts_by_group,
                    "accepted_source_counts_by_group": accepted_source_counts_by_group,
                    "underfill_source_counts_by_group": underfill_source_counts_by_group,
                    "total_underfill": total_underfill,
                    "seed_schedule": gold_seed_schedule,
                }
            }
        },
    )
    return gold_df


def _wilson_lower_bound(successes: int, n: int, z: float = 1.959963984540054) -> float:
    if n <= 0:
        return 0.0
    p = successes / n
    denom = 1.0 + (z * z / n)
    center = p + (z * z) / (2.0 * n)
    radius = z * np.sqrt((p * (1.0 - p) / n) + ((z * z) / (4.0 * n * n)))
    return float((center - radius) / denom)


def _fit_baseline_family(
    train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]
) -> dict[str, Any]:
    X_train = train[feature_cols].to_numpy(dtype=float)
    y_train = train["label"].to_numpy(dtype=int)
    X_test = test[feature_cols].to_numpy(dtype=float)
    y_test = test["label"].to_numpy(dtype=int)

    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    successes = int((y_pred == y_test).sum())
    n_test = int(len(y_test))
    wilson_lb = _wilson_lower_bound(successes=successes, n=n_test)
    auroc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else float("nan")

    return {
        "train_pairs": int(len(train)),
        "test_pairs": int(len(test)),
        "accuracy": acc,
        "auroc": auroc,
        "wilson_lower_bound": wilson_lb,
        "beats_chance_by_wilson": bool(wilson_lb > 0.5),
        "feature_columns": feature_cols,
    }


def run_baseline(cfg: V0Config) -> dict[str, Any]:
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    pairs = read_parquet(cfg.pairs_path)

    if pairs.empty:
        raise RuntimeError("pairs.parquet is empty")

    accepted = pairs[pairs["status"] == "accepted"].copy()
    if accepted.empty:
        raise RuntimeError("No accepted pairs found for baseline")

    meta_cols = [
        "circuit_id",
        "gate_count",
        "depth",
        "single_qubit_count",
        "two_qubit_count",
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
    meta = circuits[meta_cols].copy()

    left = accepted.merge(
        meta,
        left_on="circuit_i_id",
        right_on="circuit_id",
        how="left",
        suffixes=("", "_i"),
    )
    left = left.rename(
        columns={
            "gate_count": "gate_count_i",
            "depth": "depth_i",
            "single_qubit_count": "single_qubit_count_i",
            "two_qubit_count": "two_qubit_count_i",
            "dag_density": "dag_density_i",
            "dag_in_degree_mean_norm": "dag_in_degree_mean_norm_i",
            "dag_in_degree_max_norm": "dag_in_degree_max_norm_i",
            "dag_out_degree_mean_norm": "dag_out_degree_mean_norm_i",
            "dag_out_degree_max_norm": "dag_out_degree_max_norm_i",
            "layer_width_mean_norm": "layer_width_mean_norm_i",
            "layer_width_max_norm": "layer_width_max_norm_i",
            "path_depth_mean_norm": "path_depth_mean_norm_i",
            "path_depth_std_norm": "path_depth_std_norm_i",
        }
    )

    merged = left.merge(
        meta,
        left_on="circuit_j_id",
        right_on="circuit_id",
        how="left",
        suffixes=("", "_j"),
    )
    merged = merged.rename(
        columns={
            "gate_count": "gate_count_j",
            "depth": "depth_j",
            "single_qubit_count": "single_qubit_count_j",
            "two_qubit_count": "two_qubit_count_j",
            "dag_density": "dag_density_j",
            "dag_in_degree_mean_norm": "dag_in_degree_mean_norm_j",
            "dag_in_degree_max_norm": "dag_in_degree_max_norm_j",
            "dag_out_degree_mean_norm": "dag_out_degree_mean_norm_j",
            "dag_out_degree_max_norm": "dag_out_degree_max_norm_j",
            "layer_width_mean_norm": "layer_width_mean_norm_j",
            "layer_width_max_norm": "layer_width_max_norm_j",
            "path_depth_mean_norm": "path_depth_mean_norm_j",
            "path_depth_std_norm": "path_depth_std_norm_j",
        }
    )

    size_features = [
        "gate_count",
        "depth",
        "single_qubit_count",
        "two_qubit_count",
    ]
    structure_features = [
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
    for base in size_features + structure_features:
        col = f"delta_{base}"
        merged[col] = merged[f"{base}_i"] - merged[f"{base}_j"]

    feature_families = {
        "size_only": [f"delta_{base}" for base in size_features],
        "structure_only": [f"delta_{base}" for base in structure_features],
    }
    feature_families["all_features"] = (
        feature_families["size_only"] + feature_families["structure_only"]
    )

    required_cols = ["label", "split"]
    for cols in feature_families.values():
        required_cols.extend(cols)
    merged = merged.dropna(subset=sorted(set(required_cols)))
    train = merged[merged["split"] == "train"]
    test = merged[merged["split"] == "test"]

    if train.empty or test.empty:
        raise RuntimeError("Insufficient train/test accepted pairs for baseline")
    if train["label"].nunique() < 2:
        raise RuntimeError(
            "Training labels contain a single class; cannot train baseline classifier"
        )

    metrics = {
        "generated_at": _utc_now(),
        "size_only": _fit_baseline_family(
            train=train, test=test, feature_cols=feature_families["size_only"]
        ),
        "structure_only": _fit_baseline_family(
            train=train, test=test, feature_cols=feature_families["structure_only"]
        ),
        "all_features": _fit_baseline_family(
            train=train, test=test, feature_cols=feature_families["all_features"]
        ),
    }
    metrics["diagnostics"] = {
        "delta_shortcut": float(
            metrics["all_features"]["accuracy"] - metrics["structure_only"]["accuracy"]
        ),
        "delta_size": float(
            metrics["all_features"]["accuracy"] - metrics["size_only"]["accuracy"]
        ),
    }

    with open(cfg.baseline_metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    if cfg.audit_report_path.exists():
        with open(cfg.audit_report_path, "a", encoding="utf-8") as f:
            f.write("\n## Baselines\n")
            for family in ["size_only", "structure_only", "all_features"]:
                family_metrics = metrics[family]
                f.write(f"### {family}\n")
                f.write(f"- Train pairs: {family_metrics['train_pairs']}\n")
                f.write(f"- Test pairs: {family_metrics['test_pairs']}\n")
                f.write(f"- Accuracy: {family_metrics['accuracy']:.6f}\n")
                if not np.isnan(family_metrics["auroc"]):
                    f.write(f"- AUROC: {family_metrics['auroc']:.6f}\n")
                else:
                    f.write("- AUROC: NaN\n")
                f.write(
                    "- Wilson lower bound (95%): "
                    f"{family_metrics['wilson_lower_bound']:.6f}\n"
                )
                f.write(
                    "- Beats chance (Wilson > 0.5): "
                    f"{family_metrics['beats_chance_by_wilson']}\n"
                )
            f.write("## Shortcut Diagnostics\n")
            f.write(
                f"- Delta shortcut (all - structure_only): "
                f"{metrics['diagnostics']['delta_shortcut']:.6f}\n"
            )
            f.write(
                f"- Delta size (all - size_only): "
                f"{metrics['diagnostics']['delta_size']:.6f}\n"
            )
            f.write("- Interpretation: lower size-only is desirable.\n")
            f.write("- Interpretation: competitive structure-only is desirable.\n")
            f.write("- Interpretation: smaller delta_shortcut is desirable.\n")
            f.write(
                "- Interpretation: a larger drop in delta_size versus legacy suggests shortcut removal.\n"
            )

    update_manifest(
        cfg.manifest_path,
        {
            "stages": {
                "baseline": {
                    "completed_at": _utc_now(),
                    "metrics": metrics,
                }
            }
        },
    )
    return metrics


def run_all(cfg: V0Config) -> None:
    initialize_manifest(cfg)
    run_generate_circuits(cfg)
    run_estimate_exp2(cfg)
    run_split(cfg)
    run_build_pairs(cfg)
    run_gold_audit(cfg)
    run_baseline(cfg)


def validate_schema(circuits: pd.DataFrame, pairs: pd.DataFrame) -> None:
    required_circuit_cols = {
        "circuit_id",
        "split",
        "num_qubits",
        "gate_count",
        "depth",
        "single_qubit_count",
        "two_qubit_count",
        "gate_list_json",
        "param_gate_positions_json",
        "gate_matrix_json",
        "adjacency_matrix_json",
        "seed_gen",
        "origin_type",
        "parent_circuit_id",
        "mutation_op",
        "lineage_depth",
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
    }
    required_pair_cols = {
        "pair_id",
        "split",
        "num_qubits",
        "circuit_i_id",
        "circuit_j_id",
        "label",
        "estimated_margin",
        "confidence_score",
        "sample_budget_used",
        "status",
        "seed_schedule_json",
        "pair_source",
        "budget_bucket",
        "anchor_circuit_id",
        "mutation_op",
        "delta_gate_count",
        "delta_two_qubit_count",
        "delta_depth",
    }

    missing_c = sorted(required_circuit_cols - set(circuits.columns))
    missing_p = sorted(required_pair_cols - set(pairs.columns))

    if missing_c:
        raise RuntimeError(f"circuits.parquet missing required columns: {missing_c}")
    if missing_p:
        raise RuntimeError(f"pairs.parquet missing required columns: {missing_p}")


def load_both(cfg: V0Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    circuits = read_parquet(cfg.circuits_path)
    pairs = read_parquet(cfg.pairs_path)
    return circuits, pairs
