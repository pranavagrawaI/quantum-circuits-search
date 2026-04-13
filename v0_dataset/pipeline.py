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
    build_group_artifacts,
    compare_pair_with_retry,
)
from v0_dataset.seeding import derive_seed, seed_derivation_recipe


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(message: str) -> None:
    print(f"[v0_dataset] {message}", flush=True)


def _make_exp2_oracle(
    cfg: V0Config, stage: str, base_seed: int, max_m: int
) -> Exp2Oracle:
    return Exp2Oracle(
        base_seed=base_seed,
        max_m=max_m,
        sigma=cfg.gaussian_kernel_sigma,
        backend=cfg.exp2_backend_mode_for(stage),
        hybrid_min_qubits=cfg.exp2_hybrid_min_qubits,
        hybrid_min_m=cfg.exp2_hybrid_min_m,
        tensorcircuit_dtype=cfg.exp2_tensor_precision,
    )


def _exp2_runtime_diagnostics(oracle: Exp2Oracle) -> dict[str, Any]:
    snapshot = oracle.diagnostics_snapshot()
    keys = (
        "backend_selected",
        "probe_available",
        "probe_reason",
        "last_backend_device",
        "tensor_probe_available",
        "tensor_probe_reason",
        "visible_gpus",
        "selected_device",
        "jax_probe_available",
        "jax_probe_reason",
        "jax_visible_devices",
        "jax_selected_device",
        "jax_default_platform",
        "fallback_to_numpy_count",
        "runner_build_count",
        "runner_cache_hits",
        "tensor_runner_build_count",
        "tensor_runner_cache_hits",
        "jax_runner_build_count",
        "jax_runner_cache_hits",
    )
    return {str(key): snapshot.get(key) for key in keys}


def _log_exp2_runtime(stage: str, oracle: Exp2Oracle) -> dict[str, Any]:
    diagnostics = _exp2_runtime_diagnostics(oracle)
    fields = [
        f"backend_selected={diagnostics['backend_selected']}",
        f"probe_available={diagnostics['probe_available']}",
        f"probe_reason={diagnostics['probe_reason']}",
        f"last_backend_device={diagnostics['last_backend_device']}",
    ]
    if diagnostics.get("jax_default_platform"):
        fields.append(f"jax_default_platform={diagnostics['jax_default_platform']}")
    if diagnostics.get("jax_selected_device"):
        fields.append(f"jax_selected_device={diagnostics['jax_selected_device']}")
    _log(f"{stage}: exp2_runtime_diagnostics " + " ".join(fields))
    return diagnostics


def _ensure_manifest_initialized(cfg: V0Config) -> None:
    manifest = load_manifest(cfg.manifest_path)
    payload: dict[str, Any] = {}
    if not manifest.get("created_at"):
        payload["created_at"] = _utc_now()
    if manifest.get("config") != cfg.to_dict():
        payload["config"] = cfg.to_dict()
    if manifest.get("seed_derivation") != seed_derivation_recipe():
        payload["seed_derivation"] = seed_derivation_recipe()
    stage_seeds = {
        "generate": cfg.stage_seed("generate"),
        "estimate": cfg.stage_seed("estimate"),
        "split": cfg.stage_seed("split"),
        "pairs": cfg.stage_seed("pairs"),
        "gold": cfg.stage_seed("gold"),
        "baseline": cfg.stage_seed("baseline"),
        "sampling": cfg.stage_seed("sampling"),
    }
    if manifest.get("stage_seeds") != stage_seeds:
        payload["stage_seeds"] = stage_seeds
    if "stages" not in manifest:
        payload["stages"] = {}
    if payload:
        update_manifest(cfg.manifest_path, payload)


def initialize_manifest(cfg: V0Config) -> None:
    ensure_dir(cfg.artifact_dir)
    payload = {
        "created_at": _utc_now(),
        "config": cfg.to_dict(),
        "seed_derivation": seed_derivation_recipe(),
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
        "derivation_track": None,
        "window_qubits_json": None,
        "window_layer_start": None,
        "window_layer_end": None,
        "window_gate_indices_json": None,
        "exp2_cache_json": json.dumps({}, separators=(",", ":")),
    }
    for col, default in defaults.items():
        if col not in circuits.columns:
            circuits[col] = default
        else:
            circuits[col] = circuits[col].where(pd.notna(circuits[col]), default)
    return circuits


def _estimate_exp2_for_indices(
    circuits: pd.DataFrame,
    cfg: V0Config,
    indices: list[int] | None = None,
    progress_label: str = "estimate-exp2",
) -> pd.DataFrame:
    circuits = circuits.copy()
    max_m = max(cfg.m_tiers)
    oracle = _make_exp2_oracle(
        cfg=cfg,
        stage="estimate",
        base_seed=cfg.stage_seed("estimate"),
        max_m=max_m,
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

    total_targets = len(target_indices)
    for position, idx in enumerate(target_indices, start=1):
        row = circuits.loc[idx]
        gate_list = parse_gate_list(row["gate_list_json"])
        circuit_id = str(row["circuit_id"])
        num_qubits = int(row["num_qubits"])
        cache = {}
        raw_cache = row.get("exp2_cache_json")
        if isinstance(raw_cache, str) and raw_cache:
            cache = json.loads(raw_cache)
        for m in cfg.m_tiers:
            out = oracle.estimate_exp2(
                circuit_id=circuit_id,
                gate_list=gate_list,
                num_qubits=num_qubits,
                m=int(m),
            )
            circuits.at[idx, f"exp2_m{m}"] = float(out.estimate)
            circuits.at[idx, f"exp2_stderr_m{m}"] = float(out.stderr)
            cache[str(int(m))] = {
                "estimate": float(out.estimate),
                "stderr": float(out.stderr),
                "sample_count": int(out.sample_count),
                "seed_schedule": oracle.seed_schedule(num_qubits, int(m)),
            }
        circuits.at[idx, "exp2_cache_json"] = json.dumps(
            cache, sort_keys=True, separators=(",", ":")
        )
        if (
            position == 1
            or position == total_targets
            or position % 25 == 0
        ):
            _log(
                f"{progress_label}: processed {position}/{total_targets} circuits "
                f"(latest={circuit_id}, q={num_qubits})"
            )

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


def _exp2_cache_lookup(row: pd.Series | dict[str, Any], m: int) -> dict[str, Any] | None:
    raw = row.get("exp2_cache_json")
    if not raw or (isinstance(raw, float) and np.isnan(raw)):
        return None
    cache = raw if isinstance(raw, dict) else json.loads(str(raw))
    return cache.get(str(int(m)))


def _ensure_exp2_estimate_for_index(
    circuits: pd.DataFrame, cfg: V0Config, idx: int, m: int, oracle: Exp2Oracle
) -> pd.DataFrame:
    circuits = _ensure_circuit_defaults(circuits)
    row = circuits.loc[int(idx)]
    if _exp2_cache_lookup(row, int(m)) is not None:
        return circuits

    gate_list = parse_gate_list(row["gate_list_json"])
    out = oracle.estimate_exp2(
        circuit_id=str(row["circuit_id"]),
        gate_list=gate_list,
        num_qubits=int(row["num_qubits"]),
        m=int(m),
    )
    raw_cache = row.get("exp2_cache_json")
    cache = {} if not raw_cache or (isinstance(raw_cache, float) and np.isnan(raw_cache)) else json.loads(str(raw_cache))
    cache[str(int(m))] = {
        "estimate": float(out.estimate),
        "stderr": float(out.stderr),
        "sample_count": int(out.sample_count),
        "seed_schedule": oracle.seed_schedule(int(row["num_qubits"]), int(m)),
    }
    circuits.at[int(idx), "exp2_cache_json"] = json.dumps(
        cache, sort_keys=True, separators=(",", ":")
    )
    circuits.at[int(idx), f"exp2_m{int(m)}"] = float(out.estimate)
    circuits.at[int(idx), f"exp2_stderr_m{int(m)}"] = float(out.stderr)
    return circuits


def _cached_exp2_estimate(row: pd.Series | dict[str, Any], m: int) -> float | None:
    entry = _exp2_cache_lookup(row, int(m))
    if entry is None:
        return None
    return float(entry["estimate"])


def run_generate_circuits(cfg: V0Config) -> pd.DataFrame:
    _ensure_manifest_initialized(cfg)
    _log(
        f"generate-circuits: artifact_root={cfg.artifact_root} qubits={cfg.active_qubits} "
        f"circuits_per_qubit={cfg.circuits_per_qubit}"
    )
    ensure_dir(cfg.artifact_dir)

    rows: list[dict[str, Any]] = []
    for qubit in cfg.active_qubits:
        seed = cfg.stage_seed("generate") + (qubit * 10000)
        gate_count_min, gate_count_max = cfg.gate_count_range_for(int(qubit))
        rows.extend(
            build_circuit_rows(
                num_qubits=qubit,
                circuits_per_qubit=cfg.circuits_per_qubit,
                gate_count_min=gate_count_min,
                gate_count_max=gate_count_max,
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
    _log(f"generate-circuits: wrote {len(circuits)} circuits to {cfg.circuits_path}")
    return circuits


def run_estimate_exp2(cfg: V0Config) -> pd.DataFrame:
    _ensure_manifest_initialized(cfg)
    _log(
        "estimate-exp2: loading circuits from "
        f"{cfg.circuits_path} with backend_policy={cfg.exp2_backend_policy_for('estimate')}"
    )
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    circuits = _estimate_exp2_for_indices(circuits, cfg=cfg, progress_label="estimate-exp2")
    max_m = max(cfg.m_tiers)
    oracle = _make_exp2_oracle(
        cfg=cfg,
        stage="estimate",
        base_seed=cfg.stage_seed("estimate"),
        max_m=max_m,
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
                    "exp2_backend_policy": cfg.exp2_backend_policy_for("estimate"),
                    "seed_schedule": per_qubit_schedule,
                }
            }
        },
    )
    _log(f"estimate-exp2: cached tiers {cfg.m_tiers} for {len(circuits)} circuits")
    return circuits


def _stratified_split_indices(
    group_df: pd.DataFrame, cfg: V0Config, seed: int
) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}

    tmp = group_df.copy().sort_values(["gate_count", "circuit_id"]).copy()
    num_qubits = int(tmp["num_qubits"].iloc[0]) if not tmp.empty else 0
    gate_count_min, _ = cfg.gate_count_range_for(num_qubits)
    tmp["gate_bin"] = ((tmp["gate_count"] - gate_count_min) // 4).astype(int)

    for _, sub in tmp.groupby("gate_bin"):
        ordered_sub = sub.sort_values(["circuit_id"]).copy()
        idx = ordered_sub.index.to_numpy(copy=True)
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
    _ensure_manifest_initialized(cfg)
    _log(f"split: assigning train/val/test for circuits in {cfg.circuits_path}")
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    generated_mask = circuits["origin_type"] == "generated"
    circuits.loc[generated_mask, "split"] = ""

    for qubit, sub in circuits[generated_mask].groupby("num_qubits"):
        split_idx = _stratified_split_indices(
            sub, cfg=cfg, seed=cfg.stage_seed("split") + int(qubit) * 211
        )
        circuits.loc[split_idx["train"], "split"] = "train"
        circuits.loc[split_idx["val"], "split"] = "val"
        circuits.loc[split_idx["test"], "split"] = "test"

    parent_split = {
        str(row["circuit_id"]): str(row["split"])
        for row in circuits[generated_mask][["circuit_id", "split"]].to_dict("records")
    }
    unresolved = circuits[~generated_mask].index.tolist()
    while unresolved:
        pending_next: list[int] = []
        progressed = False
        for idx in unresolved:
            parent_id = circuits.at[idx, "parent_circuit_id"]
            if pd.isna(parent_id) or parent_id is None:
                raise RuntimeError(
                    f"Derived circuit {circuits.at[idx, 'circuit_id']} is missing parent_circuit_id"
                )
            parent_split_value = parent_split.get(str(parent_id))
            if parent_split_value is None:
                pending_next.append(int(idx))
                continue
            circuits.at[idx, "split"] = str(parent_split_value)
            parent_split[str(circuits.at[idx, "circuit_id"])] = str(parent_split_value)
            progressed = True
        if not pending_next:
            break
        if not progressed:
            raise RuntimeError(
                "Split assignment for derived circuits could not resolve parent lineage"
            )
        unresolved = pending_next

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
    _log(f"split: completed with counts {split_counts}")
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
    _ensure_manifest_initialized(cfg)
    _log(
        "build-pairs: loading circuits and preparing split-local ranking/equivalence generation "
        f"with backend_policy={cfg.exp2_backend_policy_for('pairs')}"
    )
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    if "split" not in circuits.columns or (circuits["split"] == "").all():
        raise RuntimeError(
            "Circuit split is missing. Run `split` stage before `build-pairs`."
        )

    generated_only = circuits[circuits["origin_type"] == "generated"].copy()
    targets = _pair_targets_by_group(generated_only, cfg)
    seen_signatures = _seed_signatures_by_qubit(circuits)
    existing_ids = set(circuits["circuit_id"].astype(str).tolist())

    oracle = _make_exp2_oracle(
        cfg=cfg,
        stage="pairs",
        base_seed=cfg.stage_seed("pairs"),
        max_m=cfg.max_compare_m,
    )

    ranking_pair_rows: list[dict[str, Any]] = []
    equivalence_pair_rows: list[dict[str, Any]] = []
    derived_rows: list[dict[str, Any]] = []
    per_group_targets: dict[str, int] = {}
    per_group_accepted: dict[str, int] = {}
    per_group_uncertain: dict[str, int] = {}
    per_group_underfill: dict[str, dict[str, int]] = {}
    per_group_tier_accepts: dict[str, dict[str, int]] = {}
    per_group_retry_attempts: dict[str, int] = {}
    per_group_retry_accepted: dict[str, int] = {}
    per_group_retry_exhausted: dict[str, int] = {}

    for (split, qubit), target in sorted(targets.items()):
        _log(f"build-pairs: group={split}_q{int(qubit)} target_ranking_pairs={int(target)}")
        group_df = generated_only[
            (generated_only["split"] == split) & (generated_only["num_qubits"] == qubit)
        ].copy()
        result = build_group_artifacts(
            group_df=group_df,
            cfg=cfg,
            oracle=oracle,
            target_accepts=int(target),
            existing_ids=existing_ids,
            seen_signatures_by_qubit=seen_signatures,
            progress_hook=lambda message, split=split, qubit=qubit: _log(
                f"build-pairs: {split}_q{int(qubit)}: {message}"
            ),
        )
        ranking_pair_rows.extend(result.ranking_rows)
        equivalence_pair_rows.extend(result.equivalence_rows)
        derived_rows.extend(result.derived_rows)
        group_key = f"{split}_q{int(qubit)}"
        per_group_targets[group_key] = int(result.ranking_target)
        per_group_accepted[group_key] = int(result.ranking_accepted)
        per_group_uncertain[group_key] = int(result.ranking_uncertain)
        per_group_underfill[group_key] = {
            str(k): int(v) for k, v in result.tier_underfill_counts.items()
        }
        per_group_tier_accepts[group_key] = {
            str(k): int(v) for k, v in result.tier_accept_counts.items()
        }
        per_group_retry_attempts[group_key] = int(result.retry_attempts)
        per_group_retry_accepted[group_key] = int(result.retry_accepted)
        per_group_retry_exhausted[group_key] = int(result.retry_exhausted)

        if result.updated_source_records:
            updates = {
                str(row["circuit_id"]): row.get("exp2_cache_json")
                for row in result.updated_source_records
            }
            mask = circuits["circuit_id"].astype(str).isin(updates)
            for idx in circuits[mask].index:
                cid = str(circuits.at[idx, "circuit_id"])
                circuits.at[idx, "exp2_cache_json"] = updates[cid]
        _log(
            f"build-pairs: group={group_key} accepted={result.ranking_accepted} "
            f"uncertain={result.ranking_uncertain} equivalence={len(result.equivalence_rows)}"
        )

    if derived_rows:
        circuits = pd.concat([circuits, pd.DataFrame(derived_rows)], ignore_index=True)

    circuits = circuits.sort_values(["num_qubits", "split", "circuit_id"]).reset_index(
        drop=True
    )
    write_parquet(circuits, cfg.circuits_path)

    ranking_pairs = pd.DataFrame(ranking_pair_rows)
    if ranking_pairs.empty:
        ranking_pairs = pd.DataFrame(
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
                "ci_low",
                "ci_high",
                "exp2_seed_schedule_json",
                "tier_used",
                "parent_circuit_id",
                "window_qubits_json",
                "window_layer_start",
                "window_layer_end",
                "window_gate_indices_json",
                "screen_probe_distances_json",
                "screen_seed_schedule_json",
                "delta_gate_count",
                "delta_two_qubit_count",
                "delta_depth",
            ]
        )
    equivalence_pairs = pd.DataFrame(equivalence_pair_rows)
    if equivalence_pairs.empty:
        equivalence_pairs = pd.DataFrame(
            columns=[
                "pair_id",
                "split",
                "num_qubits",
                "circuit_i_id",
                "circuit_j_id",
                "parent_circuit_id",
                "equivalence_op",
                "swap_left_index",
                "swap_right_index",
                "commutation_reason",
                "window_gate_indices_json",
            ]
        )

    write_parquet(ranking_pairs, cfg.ranking_pairs_path)
    write_parquet(equivalence_pairs, cfg.equivalence_pairs_path)

    accepted = int((ranking_pairs["status"] == "accepted").sum()) if not ranking_pairs.empty else 0
    uncertain = int((ranking_pairs["status"] == "uncertain").sum()) if not ranking_pairs.empty else 0
    unresolved_fraction = float(uncertain / max(1, accepted + uncertain))
    total_underfill = max(
        0, int(cfg.target_accepted_pairs_total) - int(accepted)
    )
    by_bucket = {}
    if not ranking_pairs.empty:
        g = ranking_pairs.groupby(["split", "num_qubits", "status"]).size()
        by_bucket = {f"{k[0]}_q{k[1]}_{k[2]}": int(v) for k, v in g.to_dict().items()}
    runtime_diagnostics = _log_exp2_runtime("build-pairs", oracle)

    update_manifest(
        cfg.manifest_path,
        {
            "stages": {
                "build-pairs": {
                    "completed_at": _utc_now(),
                    "ranking_pairs_total": int(len(ranking_pairs)),
                    "equivalence_pairs_total": int(len(equivalence_pairs)),
                    "ranking_pairs_accepted": accepted,
                    "ranking_pairs_uncertain": uncertain,
                    "unresolved_fraction": unresolved_fraction,
                    "by_bucket": by_bucket,
                    "target_counts_by_group": per_group_targets,
                    "accepted_counts_by_group": per_group_accepted,
                    "uncertain_counts_by_group": per_group_uncertain,
                    "tier_accept_counts_by_group": per_group_tier_accepts,
                    "retry_attempts_by_group": per_group_retry_attempts,
                    "retry_accepted_by_group": per_group_retry_accepted,
                    "retry_exhausted_by_group": per_group_retry_exhausted,
                    "underfill_by_group": per_group_underfill,
                    "total_underfill": int(total_underfill),
                    "target_accepted_pairs_total": cfg.target_accepted_pairs_total,
                    "exp2_backend_policy": cfg.exp2_backend_policy_for("pairs"),
                    "exp2_runtime_diagnostics": runtime_diagnostics,
                }
            }
        },
    )
    _log(
        f"build-pairs: wrote {len(ranking_pairs)} ranking pairs and "
        f"{len(equivalence_pairs)} equivalence pairs"
    )
    return ranking_pairs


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
    _ensure_manifest_initialized(cfg)
    _log(
        "gold-audit: starting ranking-only stability audit "
        f"with backend_policy={cfg.exp2_backend_policy_for('gold')}"
    )
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    if circuits.empty:
        raise RuntimeError("circuits.parquet is empty")

    max_tier = max(cfg.m_tiers)
    gold = _select_gold_subset(circuits, cfg)
    oracle = _make_exp2_oracle(
        cfg=cfg,
        stage="gold",
        base_seed=cfg.stage_seed("gold"),
        max_m=cfg.gold_m,
    )

    rows = []
    circuit_index_by_id = {
        str(circuits.at[idx, "circuit_id"]): int(idx) for idx in circuits.index
    }
    for position, (_, gold_row) in enumerate(gold.iterrows(), start=1):
        circuit_idx = circuit_index_by_id[str(gold_row["circuit_id"])]
        circuits = _ensure_exp2_estimate_for_index(
            circuits, cfg, int(circuit_idx), max_tier, oracle
        )
        row = circuits.loc[int(circuit_idx)]
        gate_list = parse_gate_list(row["gate_list_json"])
        circuit_id = str(row["circuit_id"])
        num_qubits = int(row["num_qubits"])

        rough = _cached_exp2_estimate(row, max_tier)
        if rough is None:
            raise RuntimeError("Failed to populate rough Exp2 cache for gold audit")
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
        if position == 1 or position == len(gold) or position % 10 == 0:
            _log(f"gold-audit: processed {position}/{len(gold)} gold circuits")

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
    tier_accept_counts_by_group: dict[str, dict[str, int]] | None = None
    target_counts_by_group: dict[str, int] | None = None
    accepted_counts_by_group: dict[str, int] | None = None
    underfill_by_group: dict[str, dict[str, int]] | None = None
    total_underfill = build_pairs_stage.get("total_underfill")
    if cfg.ranking_pairs_path.exists():
        pairs = read_parquet(cfg.ranking_pairs_path)
        if not pairs.empty:
            unresolved_fraction = float((pairs["status"] == "uncertain").mean())
    if build_pairs_stage:
        target_counts_by_group = build_pairs_stage.get("target_counts_by_group")
        accepted_counts_by_group = build_pairs_stage.get("accepted_counts_by_group")
        tier_accept_counts_by_group = build_pairs_stage.get("tier_accept_counts_by_group")
        underfill_by_group = build_pairs_stage.get("underfill_by_group")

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
    if total_underfill is not None:
        lines.extend(["## Hard-Mode Coverage"])
        if total_underfill is not None:
            lines.append(f"- Total underfill: {int(total_underfill)}")
        lines.append("")
    if target_counts_by_group or accepted_counts_by_group or tier_accept_counts_by_group or underfill_by_group:
        lines.extend(["## Per-Bucket Hard Targets"])
        for group_key in sorted((target_counts_by_group or {}).keys()):
            lines.append(f"- {group_key} target: {(target_counts_by_group or {}).get(group_key)}")
            lines.append(f"- {group_key} accepted: {(accepted_counts_by_group or {}).get(group_key)}")
            lines.append(f"- {group_key} tier accepts: {(tier_accept_counts_by_group or {}).get(group_key, {})}")
            lines.append(f"- {group_key} underfill: {(underfill_by_group or {}).get(group_key, {})}")
        lines.append("")

    write_parquet(circuits, cfg.circuits_path)

    with open(cfg.audit_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    gold_seed_schedule = {
        f"q{int(q)}": oracle.seed_schedule(int(q), cfg.gold_m)
        for q in sorted(gold_df["num_qubits"].unique().tolist())
    }
    runtime_diagnostics = _log_exp2_runtime("gold-audit", oracle)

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
                    "target_counts_by_group": target_counts_by_group,
                    "accepted_counts_by_group": accepted_counts_by_group,
                    "tier_accept_counts_by_group": tier_accept_counts_by_group,
                    "underfill_by_group": underfill_by_group,
                    "total_underfill": total_underfill,
                    "exp2_backend_policy": cfg.exp2_backend_policy_for("gold"),
                    "exp2_runtime_diagnostics": runtime_diagnostics,
                    "seed_schedule": gold_seed_schedule,
                }
            }
        },
    )
    _log(f"gold-audit: wrote audit report to {cfg.audit_report_path}")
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


def _skipped_baseline_family(feature_cols: list[str], reason: str) -> dict[str, Any]:
    return {
        "train_pairs": 0,
        "test_pairs": 0,
        "accuracy": float("nan"),
        "auroc": float("nan"),
        "wilson_lower_bound": float("nan"),
        "beats_chance_by_wilson": False,
        "feature_columns": feature_cols,
        "status": "skipped",
        "reason": reason,
    }


def run_baseline(cfg: V0Config) -> dict[str, Any]:
    _ensure_manifest_initialized(cfg)
    _log("baseline: fitting ranking baselines from accepted ranking pairs")
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    pairs = read_parquet(cfg.ranking_pairs_path)

    if pairs.empty:
        raise RuntimeError("ranking_pairs.parquet is empty")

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

    metrics = {"generated_at": _utc_now()}
    if train.empty or test.empty:
        reason = "insufficient train/test accepted pairs for baseline"
        for family_name, feature_cols in feature_families.items():
            metrics[family_name] = _skipped_baseline_family(feature_cols, reason)
    elif train["label"].nunique() < 2:
        reason = "training labels contain a single class"
        for family_name, feature_cols in feature_families.items():
            metrics[family_name] = _skipped_baseline_family(feature_cols, reason)
    else:
        metrics.update(
            {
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
        )
    metrics["diagnostics"] = {
        "delta_shortcut": float(
            metrics["all_features"]["accuracy"] - metrics["structure_only"]["accuracy"]
        )
        if not np.isnan(metrics["all_features"]["accuracy"])
        and not np.isnan(metrics["structure_only"]["accuracy"])
        else float("nan"),
        "delta_size": float(
            metrics["all_features"]["accuracy"] - metrics["size_only"]["accuracy"]
        )
        if not np.isnan(metrics["all_features"]["accuracy"])
        and not np.isnan(metrics["size_only"]["accuracy"])
        else float("nan"),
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
    _log(f"baseline: wrote metrics to {cfg.baseline_metrics_path}")
    return metrics


def run_all(cfg: V0Config) -> None:
    _log(f"run-all: starting pipeline in {cfg.artifact_root}")
    initialize_manifest(cfg)
    run_generate_circuits(cfg)
    run_estimate_exp2(cfg)
    run_split(cfg)
    run_build_pairs(cfg)
    run_gold_audit(cfg)
    run_baseline(cfg)
    _log("run-all: completed")


def run_re_audit(cfg: V0Config) -> dict[str, Any]:
    _ensure_manifest_initialized(cfg)
    _log(
        "re-audit: reevaluating frozen ranking pairs without mutating pair rows "
        f"with backend_policy={cfg.exp2_backend_policy_for('reaudit')}"
    )
    circuits = _ensure_circuit_defaults(read_parquet(cfg.circuits_path))
    ranking_pairs = read_parquet(cfg.ranking_pairs_path)
    if ranking_pairs.empty:
        raise RuntimeError("ranking_pairs.parquet is empty")

    oracle = _make_exp2_oracle(
        cfg=cfg,
        stage="reaudit",
        base_seed=cfg.stage_seed("pairs"),
        max_m=cfg.max_compare_m,
    )
    by_id = {
        str(row["circuit_id"]): row
        for row in circuits.to_dict("records")
    }
    manifest = load_manifest(cfg.manifest_path)
    stored_targets = (
        manifest.get("stages", {}).get("build-pairs", {}).get("target_counts_by_group", {})
    )
    target_counts_by_group = {
        str(group_key): int(target) for group_key, target in stored_targets.items()
    }
    for (split, qubit), target in _pair_targets_by_group(
        circuits[circuits["origin_type"] == "generated"].copy(), cfg
    ).items():
        target_counts_by_group.setdefault(f"{split}_q{int(qubit)}", int(target))

    changed_status = 0
    changed_label = 0
    resolved_from_uncertain = 0
    retry_attempts = 0
    retry_accepted = 0
    retry_exhausted = 0
    retry_attempts_by_group: dict[str, int] = {}
    retry_accepted_by_group: dict[str, int] = {}
    retry_exhausted_by_group: dict[str, int] = {}
    accepted_so_far_by_group: dict[str, int] = {}
    report_lines = [
        "# Re-audit Report",
        "",
        f"Generated at: {_utc_now()}",
        f"Audit tiers: {list(cfg.m_tiers)}",
        "",
    ]

    for position, row in enumerate(ranking_pairs.to_dict("records"), start=1):
        group_key = f"{str(row['split'])}_q{int(row['num_qubits'])}"
        rec_i = by_id[str(row["circuit_i_id"])]
        rec_j = by_id[str(row["circuit_j_id"])]
        gate_list_i = parse_gate_list(rec_i["gate_list_json"])
        gate_list_j = parse_gate_list(rec_j["gate_list_json"])
        result, retry_summary = compare_pair_with_retry(
            circuit_i=rec_i,
            circuit_j=rec_j,
            gate_list_i=gate_list_i,
            gate_list_j=gate_list_j,
            oracle=oracle,
            cfg=cfg,
            rng=np.random.default_rng(
                derive_seed(
                    cfg.global_seed,
                    "re_audit_bootstrap",
                    str(row["pair_id"]),
                    str(row["circuit_i_id"]),
                    str(row["circuit_j_id"]),
                )
            ),
            allow_retry=int(accepted_so_far_by_group.get(group_key, 0))
            < int(target_counts_by_group.get(group_key, len(ranking_pairs))),
        )
        if retry_summary.attempted:
            retry_attempts += 1
            retry_attempts_by_group[group_key] = int(
                retry_attempts_by_group.get(group_key, 0) + 1
            )
        if retry_summary.accepted:
            retry_accepted += 1
            retry_accepted_by_group[group_key] = int(
                retry_accepted_by_group.get(group_key, 0) + 1
            )
        if retry_summary.exhausted:
            retry_exhausted += 1
            retry_exhausted_by_group[group_key] = int(
                retry_exhausted_by_group.get(group_key, 0) + 1
            )
        if str(row["status"]) != result.status:
            changed_status += 1
            if str(row["status"]) == "uncertain" and result.status == "accepted":
                resolved_from_uncertain += 1
        if int(row["label"]) != int(result.label):
            changed_label += 1
        if result.status == "accepted":
            accepted_so_far_by_group[group_key] = int(
                accepted_so_far_by_group.get(group_key, 0) + 1
            )
        if (
            position == 1
            or position == len(ranking_pairs)
            or position % 50 == 0
        ):
            _log(f"re-audit: processed {position}/{len(ranking_pairs)} ranking pairs")

    report_lines.extend(
        [
            f"- Audited pairs: {len(ranking_pairs)}",
            f"- Status changes: {changed_status}",
            f"- Label changes: {changed_label}",
            f"- Uncertain -> accepted: {resolved_from_uncertain}",
            f"- Retry attempts: {retry_attempts}",
            f"- Retry accepted: {retry_accepted}",
            f"- Retry exhausted: {retry_exhausted}",
        ]
    )

    with open(cfg.re_audit_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    write_parquet(pd.DataFrame(list(by_id.values())), cfg.circuits_path)
    runtime_diagnostics = _log_exp2_runtime("re-audit", oracle)
    payload = {
        "completed_at": _utc_now(),
        "audited_pairs": int(len(ranking_pairs)),
        "status_changes": int(changed_status),
        "label_changes": int(changed_label),
        "uncertain_to_accepted": int(resolved_from_uncertain),
        "retry_attempts": int(retry_attempts),
        "retry_accepted": int(retry_accepted),
        "retry_exhausted": int(retry_exhausted),
        "retry_attempts_by_group": retry_attempts_by_group,
        "retry_accepted_by_group": retry_accepted_by_group,
        "retry_exhausted_by_group": retry_exhausted_by_group,
        "exp2_backend_policy": cfg.exp2_backend_policy_for("reaudit"),
        "exp2_runtime_diagnostics": runtime_diagnostics,
        "report_path": str(cfg.re_audit_report_path),
    }
    update_manifest(cfg.manifest_path, {"stages": {"re-audit": payload}})
    _log(f"re-audit: wrote report to {cfg.re_audit_report_path}")
    return payload


def validate_schema(
    circuits: pd.DataFrame,
    ranking_pairs: pd.DataFrame,
    equivalence_pairs: pd.DataFrame,
) -> None:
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
        "derivation_track",
        "window_qubits_json",
        "window_layer_start",
        "window_layer_end",
        "window_gate_indices_json",
        "exp2_cache_json",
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
    required_ranking_pair_cols = {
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
        "ci_low",
        "ci_high",
        "exp2_seed_schedule_json",
        "tier_used",
        "parent_circuit_id",
        "window_qubits_json",
        "window_layer_start",
        "window_layer_end",
        "window_gate_indices_json",
        "screen_probe_distances_json",
        "screen_seed_schedule_json",
        "delta_gate_count",
        "delta_two_qubit_count",
        "delta_depth",
    }
    required_equivalence_pair_cols = {
        "pair_id",
        "split",
        "num_qubits",
        "circuit_i_id",
        "circuit_j_id",
        "parent_circuit_id",
        "equivalence_op",
        "swap_left_index",
        "swap_right_index",
        "commutation_reason",
        "window_gate_indices_json",
    }

    missing_c = sorted(required_circuit_cols - set(circuits.columns))
    missing_r = sorted(required_ranking_pair_cols - set(ranking_pairs.columns))
    missing_e = sorted(required_equivalence_pair_cols - set(equivalence_pairs.columns))

    if missing_c:
        raise RuntimeError(f"circuits.parquet missing required columns: {missing_c}")
    if missing_r:
        raise RuntimeError(
            f"ranking_pairs.parquet missing required columns: {missing_r}"
        )
    if missing_e:
        raise RuntimeError(
            f"equivalence_pairs.parquet missing required columns: {missing_e}"
        )

    allowed_splits = {"train", "val", "test"}
    if circuits["circuit_id"].astype(str).duplicated().any():
        raise RuntimeError("circuits.parquet contains duplicate circuit_id values")
    if not set(circuits["split"].astype(str).unique()).issubset(allowed_splits):
        raise RuntimeError("circuits.parquet contains invalid split values")

    by_id = {
        str(row["circuit_id"]): row
        for row in circuits[
            [
                "circuit_id",
                "split",
                "num_qubits",
                "origin_type",
                "parent_circuit_id",
                "derivation_track",
            ]
        ].to_dict("records")
    }

    for row in circuits[circuits["origin_type"] != "generated"].to_dict("records"):
        parent_id = row.get("parent_circuit_id")
        if parent_id is None or pd.isna(parent_id) or str(parent_id) not in by_id:
            raise RuntimeError(
                f"Derived circuit {row['circuit_id']} has missing or unknown parent"
            )
        parent = by_id[str(parent_id)]
        if str(row["split"]) != str(parent["split"]):
            raise RuntimeError(
                f"Derived circuit {row['circuit_id']} split does not match parent"
            )
        if int(row["num_qubits"]) != int(parent["num_qubits"]):
            raise RuntimeError(
                f"Derived circuit {row['circuit_id']} num_qubits does not match parent"
            )

    ranking_forbidden_equivalence_cols = {
        "label",
        "estimated_margin",
        "confidence_score",
        "sample_budget_used",
        "status",
        "ci_low",
        "ci_high",
        "exp2_seed_schedule_json",
        "tier_used",
        "screen_probe_distances_json",
        "screen_seed_schedule_json",
    }
    unexpected_equivalence_cols = sorted(
        ranking_forbidden_equivalence_cols & set(equivalence_pairs.columns)
    )
    if unexpected_equivalence_cols:
        raise RuntimeError(
            "equivalence_pairs.parquet contains ranking-only columns: "
            f"{unexpected_equivalence_cols}"
        )

    if ranking_pairs["pair_id"].astype(str).duplicated().any():
        raise RuntimeError("ranking_pairs.parquet contains duplicate pair_id values")
    if equivalence_pairs["pair_id"].astype(str).duplicated().any():
        raise RuntimeError("equivalence_pairs.parquet contains duplicate pair_id values")

    allowed_status = {"accepted", "uncertain"}
    if not set(ranking_pairs["status"].astype(str).unique()).issubset(allowed_status):
        raise RuntimeError("ranking_pairs.parquet contains invalid status values")

    for row in ranking_pairs.to_dict("records"):
        if str(row["circuit_i_id"]) not in by_id or str(row["circuit_j_id"]) not in by_id:
            raise RuntimeError(f"Ranking pair {row['pair_id']} references unknown circuit")
        rec_i = by_id[str(row["circuit_i_id"])]
        rec_j = by_id[str(row["circuit_j_id"])]
        if str(row["split"]) != str(rec_i["split"]) or str(row["split"]) != str(rec_j["split"]):
            raise RuntimeError(f"Ranking pair {row['pair_id']} crosses splits")
        if int(row["num_qubits"]) != int(rec_i["num_qubits"]) or int(row["num_qubits"]) != int(rec_j["num_qubits"]):
            raise RuntimeError(f"Ranking pair {row['pair_id']} crosses num_qubits buckets")
        if str(rec_j["origin_type"]) != "mutation" or str(rec_j["derivation_track"]) != "ranking":
            raise RuntimeError(
                f"Ranking pair {row['pair_id']} does not point at a ranking-derived child"
            )
        if str(row["parent_circuit_id"]) != str(rec_j["parent_circuit_id"]):
            raise RuntimeError(
                f"Ranking pair {row['pair_id']} parent_circuit_id does not match child lineage"
            )
        for field in [
            "window_qubits_json",
            "window_gate_indices_json",
            "screen_probe_distances_json",
            "screen_seed_schedule_json",
            "exp2_seed_schedule_json",
        ]:
            value = row.get(field)
            if value is None or (isinstance(value, float) and np.isnan(value)):
                raise RuntimeError(f"Ranking pair {row['pair_id']} is missing {field}")
            json.loads(str(value))

    for row in equivalence_pairs.to_dict("records"):
        if str(row["circuit_i_id"]) not in by_id or str(row["circuit_j_id"]) not in by_id:
            raise RuntimeError(
                f"Equivalence pair {row['pair_id']} references unknown circuit"
            )
        rec_i = by_id[str(row["circuit_i_id"])]
        rec_j = by_id[str(row["circuit_j_id"])]
        if str(row["split"]) != str(rec_i["split"]) or str(row["split"]) != str(rec_j["split"]):
            raise RuntimeError(f"Equivalence pair {row['pair_id']} crosses splits")
        if int(row["num_qubits"]) != int(rec_i["num_qubits"]) or int(row["num_qubits"]) != int(rec_j["num_qubits"]):
            raise RuntimeError(
                f"Equivalence pair {row['pair_id']} crosses num_qubits buckets"
            )
        if str(rec_j["origin_type"]) != "mutation" or str(rec_j["derivation_track"]) != "equivalence":
            raise RuntimeError(
                f"Equivalence pair {row['pair_id']} does not point at an equivalence-derived child"
            )
        if str(row["parent_circuit_id"]) != str(rec_j["parent_circuit_id"]):
            raise RuntimeError(
                f"Equivalence pair {row['pair_id']} parent_circuit_id does not match child lineage"
            )
        json.loads(str(row["window_gate_indices_json"]))


def load_both(cfg: V0Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    circuits = read_parquet(cfg.circuits_path)
    ranking_pairs = read_parquet(cfg.ranking_pairs_path)
    equivalence_pairs = read_parquet(cfg.equivalence_pairs_path)
    return circuits, ranking_pairs, equivalence_pairs
