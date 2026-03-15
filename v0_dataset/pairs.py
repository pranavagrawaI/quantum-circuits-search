from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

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


def build_candidate_pairs(
    group_df: pd.DataFrame, target_accepts: int, cfg: V0Config, seed: int
) -> list[tuple[str, str]]:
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

    candidate_goal = max(target_accepts, target_accepts * cfg.max_pair_attempt_factor)
    near_goal = int(round(candidate_goal * cfg.near_pair_ratio))
    random_goal = int(round(candidate_goal * cfg.random_pair_ratio))
    anchor_goal = max(0, candidate_goal - near_goal - random_goal)

    used_undirected: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []

    def add_pair(a: str, b: str) -> None:
        if a == b:
            return
        key = (a, b) if a < b else (b, a)
        if key in used_undirected:
            return
        used_undirected.add(key)
        if float(rng.random()) < 0.5:
            out.append((a, b))
        else:
            out.append((b, a))

    if near_pool:
        rng.shuffle(near_pool)
        for a, b in near_pool[: min(near_goal, len(near_pool))]:
            add_pair(str(a), str(b))

    random_pool = list(all_pairs)
    rng.shuffle(random_pool)
    for a, b in random_pool[: min(random_goal, len(random_pool))]:
        add_pair(str(a), str(b))

    if anchors:
        anchor_ids = list(dict.fromkeys(anchors))
        while len(out) < candidate_goal and anchor_goal > 0:
            a = anchor_ids[int(rng.integers(0, len(anchor_ids)))]
            b = ids[int(rng.integers(0, len(ids)))]
            before = len(out)
            add_pair(str(a), str(b))
            if len(out) > before:
                anchor_goal -= 1
            else:
                if len(used_undirected) >= len(all_pairs):
                    break

    if len(out) < candidate_goal:
        for a, b in random_pool:
            if len(out) >= candidate_goal:
                break
            add_pair(str(a), str(b))

    return out


def build_pairs_for_group(
    group_df: pd.DataFrame,
    cfg: V0Config,
    oracle: Exp2Oracle,
    target_accepts: int,
    seed: int,
) -> list[dict[str, Any]]:
    if group_df.empty or target_accepts <= 0:
        return []

    rng = np.random.default_rng(seed)
    candidates = build_candidate_pairs(
        group_df, target_accepts=target_accepts, cfg=cfg, seed=seed
    )
    if not candidates:
        return []

    by_id = {
        str(row["circuit_id"]): row
        for row in group_df[
            [
                "circuit_id",
                "num_qubits",
                "gate_list_json",
                "gate_count",
                "depth",
                "split",
            ]
        ].to_dict("records")
    }

    rows: list[dict[str, Any]] = []
    accepted = 0

    for pair_idx, (cid_i, cid_j) in enumerate(candidates):
        rec_i = by_id.get(cid_i)
        rec_j = by_id.get(cid_j)
        if rec_i is None or rec_j is None:
            continue

        gate_list_i = json.loads(rec_i["gate_list_json"])
        gate_list_j = json.loads(rec_j["gate_list_json"])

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
            }
        )

        if result.status == "accepted":
            accepted += 1
            if accepted >= target_accepts:
                break

    return rows
