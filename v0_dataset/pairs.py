from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from v0_dataset.circuit import (
    build_circuit_row,
    circuit_signature,
    enabled_mutation_operator_map,
    parse_gate_list,
    validate_circuit,
)
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle


@dataclass
class CompareResult:
    label: int
    estimated_margin: float
    confidence_score: float
    sample_budget_used: int
    status: str
    ci_low: float
    ci_high: float
    seed_schedule_json: str


@dataclass(frozen=True)
class CandidatePair:
    circuit_i_id: str
    circuit_j_id: str
    pair_source: str
    budget_bucket: str
    anchor_circuit_id: str | None = None
    mutation_op: str | None = None


@dataclass
class GroupPairBuildResult:
    rows: list[dict[str, Any]]
    target_source_counts: dict[str, int]
    accepted_source_counts: dict[str, int]
    underfill_source_counts: dict[str, int]
    total_underfill: int


def bootstrap_mean_ci(
    values: np.ndarray,
    confidence: float,
    iters: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    if len(values) == 0:
        return 0.0, 0.0, 0.0
    if len(values) == 1:
        v = float(values[0])
        return v, v, 1.0 if v != 0 else 0.0

    indices = rng.integers(0, len(values), size=(iters, len(values)))
    boot_means = values[indices].mean(axis=1)

    alpha = 1.0 - confidence
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    p_neg = float(np.mean(boot_means <= 0.0))
    p_pos = float(np.mean(boot_means >= 0.0))
    confidence_score = max(0.0, 1.0 - (2.0 * min(p_neg, p_pos)))
    return low, high, confidence_score


def compare_pair(
    circuit_i: dict[str, Any],
    circuit_j: dict[str, Any],
    gate_list_i: list[dict[str, Any]],
    gate_list_j: list[dict[str, Any]],
    oracle: Exp2Oracle,
    m_tiers: list[int],
    confidence: float,
    margin_floor: float,
    bootstrap_iters: int,
    rng: np.random.Generator,
) -> CompareResult:
    num_qubits = int(circuit_i["num_qubits"])
    last_margin = 0.0
    last_low = 0.0
    last_high = 0.0
    last_conf = 0.0
    tiers = sorted(int(x) for x in m_tiers)
    last_m = int(tiers[-1])

    for m in tiers:
        h_i = oracle.get_h_terms(
            str(circuit_i["circuit_id"]), gate_list_i, num_qubits, int(m)
        )
        h_j = oracle.get_h_terms(
            str(circuit_j["circuit_id"]), gate_list_j, num_qubits, int(m)
        )
        delta = h_i - h_j

        margin = float(delta.mean())
        low, high, conf_score = bootstrap_mean_ci(
            delta, confidence=confidence, iters=bootstrap_iters, rng=rng
        )

        last_margin = margin
        last_low = low
        last_high = high
        last_conf = conf_score
        last_m = int(m)

        ci_excludes_zero = (high < 0.0) or (low > 0.0)
        if ci_excludes_zero and abs(margin) >= margin_floor:
            seed_schedule = oracle.seed_schedule(num_qubits, m)
            return CompareResult(
                label=1 if margin > 0 else 0,
                estimated_margin=margin,
                confidence_score=conf_score,
                sample_budget_used=int(m),
                status="accepted",
                ci_low=low,
                ci_high=high,
                seed_schedule_json=json.dumps(seed_schedule, separators=(",", ":")),
            )

    seed_schedule = oracle.seed_schedule(num_qubits, last_m)
    return CompareResult(
        label=1 if last_margin > 0 else 0,
        estimated_margin=last_margin,
        confidence_score=last_conf,
        sample_budget_used=last_m,
        status="uncertain",
        ci_low=last_low,
        ci_high=last_high,
        seed_schedule_json=json.dumps(seed_schedule, separators=(",", ":")),
    )


def _candidate_goal(target_accepts: int, cfg: V0Config) -> int:
    return max(target_accepts, target_accepts * cfg.max_pair_attempt_factor)


def matched_source_targets(target_accepts: int, cfg: V0Config) -> dict[str, int]:
    exact_target = int(round(target_accepts * cfg.matched_exact_budget_ratio))
    mutation_target = int(round(target_accepts * cfg.matched_mutation_ratio))
    random_target = max(0, int(target_accepts) - exact_target - mutation_target)
    return {
        "exact_budget": exact_target,
        "mutation": mutation_target,
        "random": random_target,
    }


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _budget_bucket(
    rec_a: dict[str, Any], rec_b: dict[str, Any], cfg: V0Config
) -> str | None:
    gate_delta = abs(int(rec_a["gate_count"]) - int(rec_b["gate_count"]))
    two_q_delta = abs(int(rec_a["two_qubit_count"]) - int(rec_b["two_qubit_count"]))
    depth_delta = abs(int(rec_a["depth"]) - int(rec_b["depth"]))

    if gate_delta > int(cfg.matched_gate_tolerance):
        return None
    if two_q_delta > int(cfg.matched_two_qubit_tolerance):
        return None

    if depth_delta == 0:
        return "exact_budget"
    if cfg.hard_near_budget_depth_only and depth_delta <= int(
        cfg.matched_depth_tolerance
    ):
        return "near_budget"
    if depth_delta <= int(cfg.matched_depth_tolerance):
        return "near_budget"
    return None


def _add_oriented_candidate(
    out: list[CandidatePair],
    used_undirected: set[tuple[str, str]],
    candidate: CandidatePair,
    rng: np.random.Generator,
) -> bool:
    key = _pair_key(candidate.circuit_i_id, candidate.circuit_j_id)
    if candidate.circuit_i_id == candidate.circuit_j_id or key in used_undirected:
        return False

    used_undirected.add(key)
    if float(rng.random()) < 0.5:
        out.append(candidate)
    else:
        out.append(
            CandidatePair(
                circuit_i_id=candidate.circuit_j_id,
                circuit_j_id=candidate.circuit_i_id,
                pair_source=candidate.pair_source,
                budget_bucket=candidate.budget_bucket,
                anchor_circuit_id=candidate.anchor_circuit_id,
                mutation_op=candidate.mutation_op,
            )
        )
    return True


def _build_candidate_pairs_legacy(
    group_df: pd.DataFrame, target_accepts: int, cfg: V0Config, seed: int
) -> list[CandidatePair]:
    rng = np.random.default_rng(seed)
    circuits = (
        group_df[["circuit_id", "gate_count", "depth"]].copy().reset_index(drop=True)
    )
    ids = circuits["circuit_id"].tolist()

    if len(ids) < 2:
        return []

    all_pairs = [(a, b) for a, b in combinations(ids, 2)]
    metadata = circuits.set_index("circuit_id")

    near_pool = []
    for a, b in all_pairs:
        if (
            abs(int(metadata.at[a, "gate_count"]) - int(metadata.at[b, "gate_count"]))
            <= 4
            and abs(int(metadata.at[a, "depth"]) - int(metadata.at[b, "depth"])) <= 3
        ):
            near_pool.append((a, b))

    gate_bins = ((circuits["gate_count"] - circuits["gate_count"].min()) // 4).astype(
        int
    )
    depth_bins = (circuits["depth"] // 3).astype(int)
    circuits["anchor_bin"] = list(zip(gate_bins.tolist(), depth_bins.tolist()))

    anchor_target = max(1, int(round(cfg.anchor_fraction * len(circuits))))
    anchors = []
    for _, grp in circuits.groupby("anchor_bin"):
        pick = grp.iloc[int(rng.integers(0, len(grp)))]
        anchors.append(str(pick["circuit_id"]))
        if len(anchors) >= anchor_target:
            break

    if len(anchors) < anchor_target:
        remaining = [cid for cid in ids if cid not in set(anchors)]
        rng.shuffle(remaining)
        anchors.extend(remaining[: max(0, anchor_target - len(anchors))])

    candidate_goal = _candidate_goal(target_accepts, cfg)
    near_goal = int(round(candidate_goal * cfg.near_pair_ratio))
    random_goal = int(round(candidate_goal * cfg.random_pair_ratio))
    anchor_goal = max(0, candidate_goal - near_goal - random_goal)

    used_undirected: set[tuple[str, str]] = set()
    out: list[CandidatePair] = []

    if near_pool:
        rng.shuffle(near_pool)
        for a, b in near_pool[: min(near_goal, len(near_pool))]:
            _add_oriented_candidate(
                out,
                used_undirected,
                CandidatePair(str(a), str(b), "random", "exact_budget"),
                rng,
            )

    random_pool = list(all_pairs)
    rng.shuffle(random_pool)
    for a, b in random_pool[: min(random_goal, len(random_pool))]:
        _add_oriented_candidate(
            out,
            used_undirected,
            CandidatePair(str(a), str(b), "random", "exact_budget"),
            rng,
        )

    if anchors:
        anchor_ids = list(dict.fromkeys(anchors))
        while len(out) < candidate_goal and anchor_goal > 0:
            a = anchor_ids[int(rng.integers(0, len(anchor_ids)))]
            b = ids[int(rng.integers(0, len(ids)))]
            added = _add_oriented_candidate(
                out,
                used_undirected,
                CandidatePair(str(a), str(b), "random", "exact_budget"),
                rng,
            )
            if added:
                anchor_goal -= 1
            elif len(used_undirected) >= len(all_pairs):
                break

    if len(out) < candidate_goal:
        for a, b in random_pool:
            if len(out) >= candidate_goal:
                break
            _add_oriented_candidate(
                out,
                used_undirected,
                CandidatePair(str(a), str(b), "random", "exact_budget"),
                rng,
            )

    return out


def _source_attempt_count(target: int, cfg: V0Config) -> int:
    if target <= 0:
        return 0
    return max(target, target * cfg.max_pair_attempt_factor)


def _build_candidate_pairs_matched_budget(
    group_df: pd.DataFrame, target_accepts: int, cfg: V0Config, seed: int
) -> tuple[list[CandidatePair], dict[str, int]]:
    rng = np.random.default_rng(seed)
    source_targets = matched_source_targets(target_accepts, cfg)

    generated = group_df[group_df["origin_type"] == "generated"].copy()
    mutation_rows = group_df[group_df["origin_type"] == "mutation"].copy()

    by_id = {
        str(row["circuit_id"]): row
        for row in group_df[
            [
                "circuit_id",
                "gate_count",
                "depth",
                "two_qubit_count",
                "origin_type",
                "parent_circuit_id",
                "mutation_op",
            ]
        ].to_dict("records")
    }
    generated_ids = generated["circuit_id"].astype(str).tolist()

    exact_pool: list[CandidatePair] = []
    near_pool: list[CandidatePair] = []
    for a, b in combinations(generated_ids, 2):
        bucket = _budget_bucket(by_id[a], by_id[b], cfg)
        if bucket == "exact_budget":
            exact_pool.append(CandidatePair(a, b, "exact_budget", bucket))
        elif bucket == "near_budget":
            near_pool.append(CandidatePair(a, b, "exact_budget", bucket))

    mutation_pool: list[CandidatePair] = []
    for row in mutation_rows.to_dict("records"):
        parent_id = row.get("parent_circuit_id")
        child_id = str(row["circuit_id"])
        if not parent_id or str(parent_id) not in by_id:
            continue
        parent_rec = by_id[str(parent_id)]
        if not cfg.allow_mutation_of_mutation and parent_rec["origin_type"] != "generated":
            continue
        bucket = _budget_bucket(parent_rec, row, cfg)
        if bucket is None:
            continue
        mutation_pool.append(
            CandidatePair(
                str(parent_id),
                child_id,
                "mutation",
                bucket,
                anchor_circuit_id=str(parent_id),
                mutation_op=str(row["mutation_op"]) if pd.notna(row["mutation_op"]) else None,
            )
        )

    rng.shuffle(exact_pool)
    rng.shuffle(near_pool)
    rng.shuffle(mutation_pool)

    mutation_primary = mutation_pool[
        : min(len(mutation_pool), _source_attempt_count(source_targets["mutation"], cfg))
    ]
    exact_primary_count = _source_attempt_count(source_targets["exact_budget"], cfg)
    exact_primary = exact_pool[: min(len(exact_pool), exact_primary_count)]

    remaining_exact = exact_pool[len(exact_primary) :]
    random_attempt_count = _source_attempt_count(source_targets["random"], cfg)
    random_primary_raw = remaining_exact[: min(len(remaining_exact), random_attempt_count)]
    random_primary = [
        CandidatePair(
            circuit_i_id=candidate.circuit_i_id,
            circuit_j_id=candidate.circuit_j_id,
            pair_source="random",
            budget_bucket=candidate.budget_bucket,
        )
        for candidate in random_primary_raw
    ]
    remaining_exact_backfill = remaining_exact[len(random_primary_raw) :]

    ordered_candidates = (
        mutation_primary
        + exact_primary
        + random_primary
        + remaining_exact_backfill
        + near_pool
    )

    used_undirected: set[tuple[str, str]] = set()
    out: list[CandidatePair] = []
    for candidate in ordered_candidates:
        _add_oriented_candidate(out, used_undirected, candidate, rng)

    return out, source_targets


def build_candidate_pairs(
    group_df: pd.DataFrame, target_accepts: int, cfg: V0Config, seed: int
) -> tuple[list[CandidatePair], dict[str, int]]:
    if cfg.pair_mode == "matched_budget":
        return _build_candidate_pairs_matched_budget(
            group_df=group_df, target_accepts=target_accepts, cfg=cfg, seed=seed
        )
    return _build_candidate_pairs_legacy(
        group_df=group_df, target_accepts=target_accepts, cfg=cfg, seed=seed
    ), {}


def _next_mutation_circuit_id(parent_id: str, existing_ids: set[str]) -> str:
    suffix = 0
    while True:
        candidate = f"{parent_id}_mut_{suffix:02d}"
        if candidate not in existing_ids:
            existing_ids.add(candidate)
            return candidate
        suffix += 1


def generate_mutation_rows_for_group(
    group_df: pd.DataFrame,
    target_accepts: int,
    cfg: V0Config,
    seed: int,
    seen_signatures_by_qubit: dict[int, set[tuple[tuple[Any, ...], ...]]],
    existing_ids: set[str],
) -> list[dict[str, Any]]:
    if target_accepts <= 0 or group_df.empty:
        return []

    if cfg.allow_mutation_of_mutation:
        anchors_df = group_df.copy()
    else:
        anchors_df = group_df[group_df["origin_type"] == "generated"].copy()
    if anchors_df.empty:
        return []

    mutation_target = matched_source_targets(target_accepts, cfg)["mutation"]
    mutation_goal = _source_attempt_count(mutation_target, cfg)
    if mutation_goal <= 0:
        return []

    rng = np.random.default_rng(seed)
    operators = list(
        enabled_mutation_operator_map(cfg.enable_experimental_cz_shift).items()
    )
    anchors = anchors_df.to_dict("records")
    rng.shuffle(anchors)

    max_attempts = max(1, len(anchors) * max(1, cfg.mutation_attempts_per_anchor))
    num_qubits = int(anchors_df["num_qubits"].iloc[0])
    seen_signatures = seen_signatures_by_qubit.setdefault(num_qubits, set())

    rows: list[dict[str, Any]] = []
    attempts = 0
    anchor_cursor = 0

    while len(rows) < mutation_goal and attempts < max_attempts:
        anchor = anchors[anchor_cursor % len(anchors)]
        anchor_cursor += 1
        attempts += 1

        anchor_gate_list = parse_gate_list(anchor["gate_list_json"])
        rng.shuffle(operators)

        for op_name, op_fn in operators:
            mutated_gate_list = op_fn(anchor_gate_list, rng)
            if mutated_gate_list is None:
                continue

            mutated_signature = circuit_signature(mutated_gate_list)
            if mutated_signature == circuit_signature(anchor_gate_list):
                continue
            if mutated_signature in seen_signatures:
                continue

            try:
                validate_circuit(mutated_gate_list, num_qubits)
            except ValueError:
                continue

            mutation_row = build_circuit_row(
                circuit_id=_next_mutation_circuit_id(
                    str(anchor["circuit_id"]), existing_ids
                ),
                gate_list=mutated_gate_list,
                num_qubits=num_qubits,
                split=str(anchor["split"]),
                seed_gen=seed + attempts,
                origin_type="mutation",
                parent_circuit_id=str(anchor["circuit_id"]),
                mutation_op=op_name,
                lineage_depth=int(anchor.get("lineage_depth", 0)) + 1,
            )

            if mutation_row["gate_count"] != int(anchor["gate_count"]):
                continue
            if mutation_row["two_qubit_count"] != int(anchor["two_qubit_count"]):
                continue
            if _budget_bucket(anchor, mutation_row, cfg) is None:
                continue
            if mutation_row["adjacency_matrix_json"] == anchor["adjacency_matrix_json"]:
                continue

            rows.append(mutation_row)
            seen_signatures.add(mutated_signature)
            break

    return rows


def build_pairs_for_group(
    group_df: pd.DataFrame,
    cfg: V0Config,
    oracle: Exp2Oracle,
    target_accepts: int,
    seed: int,
) -> GroupPairBuildResult:
    if group_df.empty or target_accepts <= 0:
        return GroupPairBuildResult([], {}, {}, {}, int(target_accepts))

    rng = np.random.default_rng(seed)
    candidates, source_targets = build_candidate_pairs(
        group_df, target_accepts=target_accepts, cfg=cfg, seed=seed
    )
    if not candidates:
        total_underfill = int(target_accepts) if cfg.pair_mode == "matched_budget" else 0
        return GroupPairBuildResult(
            [],
            source_targets,
            {key: 0 for key in source_targets},
            dict(source_targets),
            total_underfill,
        )

    by_id = {
        str(row["circuit_id"]): row
        for row in group_df[
            [
                "circuit_id",
                "num_qubits",
                "gate_list_json",
                "gate_count",
                "depth",
                "two_qubit_count",
                "split",
            ]
        ].to_dict("records")
    }

    rows: list[dict[str, Any]] = []
    accepted = 0
    accepted_source_counts = {key: 0 for key in source_targets}

    for pair_idx, candidate in enumerate(candidates):
        cid_i = candidate.circuit_i_id
        cid_j = candidate.circuit_j_id
        rec_i = by_id.get(cid_i)
        rec_j = by_id.get(cid_j)
        if rec_i is None or rec_j is None:
            continue

        gate_list_i = parse_gate_list(rec_i["gate_list_json"])
        gate_list_j = parse_gate_list(rec_j["gate_list_json"])

        result = compare_pair(
            circuit_i=rec_i,
            circuit_j=rec_j,
            gate_list_i=gate_list_i,
            gate_list_j=gate_list_j,
            oracle=oracle,
            m_tiers=cfg.m_tiers,
            confidence=cfg.confidence,
            margin_floor=cfg.margin_floor,
            bootstrap_iters=cfg.bootstrap_iters,
            rng=rng,
        )

        rows.append(
            {
                "pair_id": f"{rec_i['split']}_q{rec_i['num_qubits']}_{pair_idx:06d}",
                "split": rec_i["split"],
                "num_qubits": int(rec_i["num_qubits"]),
                "circuit_i_id": cid_i,
                "circuit_j_id": cid_j,
                "label": int(result.label),
                "estimated_margin": float(result.estimated_margin),
                "confidence_score": float(result.confidence_score),
                "sample_budget_used": int(result.sample_budget_used),
                "status": result.status,
                "seed_schedule_json": result.seed_schedule_json,
                "ci_low": float(result.ci_low),
                "ci_high": float(result.ci_high),
                "pair_source": candidate.pair_source,
                "budget_bucket": candidate.budget_bucket,
                "anchor_circuit_id": candidate.anchor_circuit_id,
                "mutation_op": candidate.mutation_op,
                "delta_gate_count": int(rec_i["gate_count"]) - int(rec_j["gate_count"]),
                "delta_two_qubit_count": int(rec_i["two_qubit_count"])
                - int(rec_j["two_qubit_count"]),
                "delta_depth": int(rec_i["depth"]) - int(rec_j["depth"]),
            }
        )

        if result.status == "accepted":
            accepted += 1
            if candidate.pair_source in accepted_source_counts:
                accepted_source_counts[candidate.pair_source] += 1
            if accepted >= target_accepts:
                break

    underfill_source_counts = {
        key: max(0, int(source_targets.get(key, 0)) - int(accepted_source_counts.get(key, 0)))
        for key in source_targets
    }
    total_underfill = max(0, int(target_accepts) - int(accepted))
    return GroupPairBuildResult(
        rows=rows,
        target_source_counts=source_targets,
        accepted_source_counts=accepted_source_counts,
        underfill_source_counts=underfill_source_counts,
        total_underfill=total_underfill,
    )
