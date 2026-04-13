from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable

import numpy as np
import pandas as pd

from v0_dataset.circuit import (
    assign_gate_layers,
    build_circuit_row,
    circuit_signature,
    gate_qubits,
    nearest_neighbor_edges,
    parse_gate_list,
    validate_circuit,
)
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle
from v0_dataset.seeding import derive_rng, derive_seed


MAX_EQUIVALENCE_ATTEMPTS_PER_ANCHOR = 4
MAX_RESYNTHESIS_ATTEMPTS_PER_WINDOW = 8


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
class WindowSpec:
    qubits: tuple[int, ...]
    layer_start: int
    layer_end: int
    gate_indices: tuple[int, ...]


@dataclass
class GroupBuildResult:
    updated_source_records: list[dict[str, Any]]
    derived_rows: list[dict[str, Any]]
    ranking_rows: list[dict[str, Any]]
    equivalence_rows: list[dict[str, Any]]
    ranking_target: int
    ranking_accepted: int
    ranking_uncertain: int
    tier_accept_counts: dict[str, int]
    tier_underfill_counts: dict[str, int]
    retry_attempts: int
    retry_accepted: int
    retry_exhausted: int


@dataclass(frozen=True)
class RetrySummary:
    attempted: bool
    accepted: bool
    exhausted: bool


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


def _compare_pair_at_tier(
    circuit_i: dict[str, Any],
    circuit_j: dict[str, Any],
    gate_list_i: list[dict[str, Any]],
    gate_list_j: list[dict[str, Any]],
    oracle: Exp2Oracle,
    m: int,
    confidence: float,
    margin_floor: float,
    bootstrap_iters: int,
    rng: np.random.Generator,
) -> CompareResult:
    num_qubits = int(circuit_i["num_qubits"])
    h_i = oracle.get_h_terms(str(circuit_i["circuit_id"]), gate_list_i, num_qubits, int(m))
    h_j = oracle.get_h_terms(str(circuit_j["circuit_id"]), gate_list_j, num_qubits, int(m))
    delta = h_i - h_j

    margin = float(delta.mean()) if len(delta) else 0.0
    low, high, conf_score = bootstrap_mean_ci(
        delta, confidence=confidence, iters=bootstrap_iters, rng=rng
    )
    ci_excludes_zero = (high < 0.0) or (low > 0.0)
    status = "accepted" if ci_excludes_zero and abs(margin) >= margin_floor else "uncertain"
    seed_schedule = oracle.seed_schedule(num_qubits, int(m))
    return CompareResult(
        label=1 if margin > 0 else 0,
        estimated_margin=margin,
        confidence_score=conf_score,
        sample_budget_used=int(m),
        status=status,
        ci_low=low,
        ci_high=high,
        seed_schedule_json=json.dumps(seed_schedule, separators=(",", ":")),
    )


def _ci_excludes_zero(low: float, high: float) -> bool:
    return (high < 0.0) or (low > 0.0)


def _is_variance_limited_uncertain(result: CompareResult, cfg: V0Config) -> bool:
    if str(result.status) != "uncertain":
        return False
    if _ci_excludes_zero(float(result.ci_low), float(result.ci_high)):
        return False
    return abs(float(result.estimated_margin)) >= float(cfg.margin_floor)


def _clone_gate_list(gate_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": str(gate["name"]),
            "act_on": [int(q) for q in gate["act_on"]],
            "parametric": bool(gate.get("parametric", gate["name"] == "U3")),
        }
        for gate in gate_list
    ]


def _tier_label(qubit_count: int, layer_count: int) -> str:
    return f"k{int(qubit_count)}_l{int(layer_count)}"


def _parse_exp2_cache(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("exp2_cache_json")
    if not raw or (isinstance(raw, float) and np.isnan(raw)):
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    return json.loads(str(raw))


def _store_exp2_cache(record: dict[str, Any], cache: dict[str, Any]) -> None:
    record["exp2_cache_json"] = json.dumps(cache, sort_keys=True, separators=(",", ":"))


def _ensure_exp2_cache_entry(
    record: dict[str, Any],
    gate_list: list[dict[str, Any]],
    oracle: Exp2Oracle,
    m: int,
) -> None:
    key = str(int(m))
    cache = _parse_exp2_cache(record)
    if key in cache:
        return

    out = oracle.estimate_exp2(
        circuit_id=str(record["circuit_id"]),
        gate_list=gate_list,
        num_qubits=int(record["num_qubits"]),
        m=int(m),
    )
    cache[key] = {
        "estimate": float(out.estimate),
        "stderr": float(out.stderr),
        "sample_count": int(out.sample_count),
        "seed_schedule": oracle.seed_schedule(int(record["num_qubits"]), int(m)),
    }
    _store_exp2_cache(record, cache)


def compare_pair_with_caching(
    circuit_i: dict[str, Any],
    circuit_j: dict[str, Any],
    gate_list_i: list[dict[str, Any]],
    gate_list_j: list[dict[str, Any]],
    oracle: Exp2Oracle,
    cfg: V0Config,
    rng: np.random.Generator,
) -> CompareResult:
    result, _ = compare_pair_with_retry(
        circuit_i=circuit_i,
        circuit_j=circuit_j,
        gate_list_i=gate_list_i,
        gate_list_j=gate_list_j,
        oracle=oracle,
        cfg=cfg,
        rng=rng,
        allow_retry=False,
    )
    return result


def compare_pair_with_retry(
    circuit_i: dict[str, Any],
    circuit_j: dict[str, Any],
    gate_list_i: list[dict[str, Any]],
    gate_list_j: list[dict[str, Any]],
    oracle: Exp2Oracle,
    cfg: V0Config,
    rng: np.random.Generator,
    allow_retry: bool,
) -> tuple[CompareResult, RetrySummary]:
    last_result: CompareResult | None = None
    for m in sorted(int(x) for x in cfg.m_tiers):
        _ensure_exp2_cache_entry(circuit_i, gate_list_i, oracle, int(m))
        _ensure_exp2_cache_entry(circuit_j, gate_list_j, oracle, int(m))
        result = _compare_pair_at_tier(
            circuit_i=circuit_i,
            circuit_j=circuit_j,
            gate_list_i=gate_list_i,
            gate_list_j=gate_list_j,
            oracle=oracle,
            m=int(m),
            confidence=cfg.confidence,
            margin_floor=cfg.margin_floor,
            bootstrap_iters=cfg.bootstrap_iters,
            rng=rng,
        )
        last_result = result
        if result.status == "accepted":
            return result, RetrySummary(False, False, False)

    if last_result is None:
        raise RuntimeError("No m tiers configured for pair comparison")
    if not allow_retry or not _is_variance_limited_uncertain(last_result, cfg):
        return last_result, RetrySummary(False, False, False)

    retry_tiers = [
        int(m)
        for m in cfg.uncertain_retry_m_tiers_for(int(circuit_i["num_qubits"]))
        if int(m) > int(last_result.sample_budget_used)
    ]
    if not retry_tiers:
        return last_result, RetrySummary(False, False, False)

    attempted = False
    for m in retry_tiers:
        attempted = True
        _ensure_exp2_cache_entry(circuit_i, gate_list_i, oracle, int(m))
        _ensure_exp2_cache_entry(circuit_j, gate_list_j, oracle, int(m))
        result = _compare_pair_at_tier(
            circuit_i=circuit_i,
            circuit_j=circuit_j,
            gate_list_i=gate_list_i,
            gate_list_j=gate_list_j,
            oracle=oracle,
            m=int(m),
            confidence=cfg.confidence,
            margin_floor=cfg.margin_floor,
            bootstrap_iters=cfg.bootstrap_iters,
            rng=rng,
        )
        last_result = result
        if result.status == "accepted":
            return result, RetrySummary(True, True, False)

    return last_result, RetrySummary(attempted, False, attempted)


def adjacent_commuting_candidates(
    gate_list: list[dict[str, Any]],
) -> list[tuple[int, int, str]]:
    candidates: list[tuple[int, int, str]] = []
    for idx in range(len(gate_list) - 1):
        left = gate_list[idx]
        right = gate_list[idx + 1]
        if gate_qubits(left).isdisjoint(gate_qubits(right)):
            candidates.append((idx, idx + 1, "disjoint_support"))
            continue
        if left["name"] == "CZ" and right["name"] == "CZ":
            candidates.append((idx, idx + 1, "cz_cz_commuting"))
    return candidates


def apply_adjacent_commuting_swap(
    gate_list: list[dict[str, Any]], left_idx: int, right_idx: int
) -> list[dict[str, Any]]:
    mutated = _clone_gate_list(gate_list)
    mutated[left_idx], mutated[right_idx] = mutated[right_idx], mutated[left_idx]
    return mutated


def enumerate_wire_convex_windows(
    gate_list: list[dict[str, Any]],
    num_qubits: int,
    window_qubits: int,
    window_layers: int,
    gate_fraction_cap: float,
    cz_fraction_cap: float,
) -> list[WindowSpec]:
    if not gate_list:
        return []

    layers = assign_gate_layers(gate_list, num_qubits)
    max_layer = max(layers)
    total_gate_count = len(gate_list)
    total_cz_count = sum(1 for gate in gate_list if gate["name"] == "CZ")
    seen: set[tuple[tuple[int, ...], int, int, tuple[int, ...]]] = set()
    windows: list[WindowSpec] = []

    per_qubit_gate_indices: dict[int, list[int]] = {q: [] for q in range(num_qubits)}
    for idx, gate in enumerate(gate_list):
        for q in gate_qubits(gate):
            per_qubit_gate_indices[int(q)].append(idx)

    for qubits in combinations(range(num_qubits), int(window_qubits)):
        qubit_set = set(int(q) for q in qubits)
        for layer_start in range(1, max_layer - int(window_layers) + 2):
            layer_end = layer_start + int(window_layers) - 1
            gate_indices: list[int] = []
            invalid = False

            for idx, gate in enumerate(gate_list):
                if not (layer_start <= layers[idx] <= layer_end):
                    continue
                touched = gate_qubits(gate)
                if touched & qubit_set:
                    if not touched.issubset(qubit_set):
                        invalid = True
                        break
                    gate_indices.append(idx)

            if invalid or not gate_indices:
                continue

            gate_index_set = set(gate_indices)
            for q in qubits:
                wire_indices = per_qubit_gate_indices[int(q)]
                selected_positions = [
                    pos
                    for pos, gate_idx in enumerate(wire_indices)
                    if gate_idx in gate_index_set
                ]
                if not selected_positions:
                    invalid = True
                    break
                start = min(selected_positions)
                stop = max(selected_positions)
                if selected_positions != list(range(start, stop + 1)):
                    invalid = True
                    break
                first_gate_idx = wire_indices[start]
                last_gate_idx = wire_indices[stop]
                if int(layers[first_gate_idx]) < int(layer_start):
                    invalid = True
                    break
                if int(layers[last_gate_idx]) > int(layer_end):
                    invalid = True
                    break
                if start > 0:
                    predecessor_idx = wire_indices[start - 1]
                    if int(layers[predecessor_idx]) >= int(layer_start):
                        invalid = True
                        break
                if stop + 1 < len(wire_indices):
                    successor_idx = wire_indices[stop + 1]
                    if int(layers[successor_idx]) <= int(layer_end):
                        invalid = True
                        break

            if invalid:
                continue

            local_gate_count = len(gate_indices)
            local_cz_count = sum(
                1 for idx in gate_indices if gate_list[idx]["name"] == "CZ"
            )
            if float(local_gate_count) > float(total_gate_count) * float(gate_fraction_cap):
                continue
            if total_cz_count == 0:
                if local_cz_count > 0:
                    continue
            elif float(local_cz_count) > float(total_cz_count) * float(cz_fraction_cap):
                continue

            window = WindowSpec(
                qubits=tuple(int(q) for q in qubits),
                layer_start=int(layer_start),
                layer_end=int(layer_end),
                gate_indices=tuple(int(idx) for idx in gate_indices),
            )
            key = (
                tuple(window.qubits),
                int(window.layer_start),
                int(window.layer_end),
                tuple(window.gate_indices),
            )
            if key in seen:
                continue
            seen.add(key)
            windows.append(window)

    return windows


def _window_gate_list(
    gate_list: list[dict[str, Any]], window: WindowSpec
) -> list[dict[str, Any]]:
    return [_clone_gate_list([gate_list[idx]])[0] for idx in window.gate_indices]


def _local_counts(gate_list: list[dict[str, Any]]) -> tuple[int, int]:
    u3_count = sum(1 for gate in gate_list if gate["name"] == "U3")
    cz_count = sum(1 for gate in gate_list if gate["name"] == "CZ")
    return u3_count, cz_count


def _rewrite_window_gate_positions(
    gate_list: list[dict[str, Any]],
    window: WindowSpec,
    new_window_gate_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(window.gate_indices) != len(new_window_gate_list):
        raise ValueError("Window rewrite must preserve gate count")
    mutated = _clone_gate_list(gate_list)
    for offset, gate_idx in enumerate(window.gate_indices):
        mutated[int(gate_idx)] = _clone_gate_list([new_window_gate_list[offset]])[0]
    return mutated


def _generate_local_resynthesis(
    window: WindowSpec,
    original_window_gate_list: list[dict[str, Any]],
    num_qubits: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]] | None:
    u3_count, cz_count = _local_counts(original_window_gate_list)
    local_qubits = list(window.qubits)
    valid_edges = [
        edge
        for edge in nearest_neighbor_edges(num_qubits)
        if edge[0] in set(local_qubits) and edge[1] in set(local_qubits)
    ]
    if cz_count > 0 and not valid_edges:
        return None

    gate_types = (["U3"] * u3_count) + (["CZ"] * cz_count)
    rng.shuffle(gate_types)
    out: list[dict[str, Any]] = []
    for gate_name in gate_types:
        if gate_name == "U3":
            q = int(local_qubits[int(rng.integers(0, len(local_qubits)))])
            out.append({"name": "U3", "act_on": [q], "parametric": True})
        else:
            edge = valid_edges[int(rng.integers(0, len(valid_edges)))]
            out.append(
                {
                    "name": "CZ",
                    "act_on": [int(edge[0]), int(edge[1])],
                    "parametric": False,
                }
            )
    return out


def _u3_matrix(theta: float, phi: float, lam: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=np.complex128,
    )


def _apply_single_qubit(
    state: np.ndarray, mat: np.ndarray, qubit: int, num_qubits: int
) -> np.ndarray:
    tensor = state.reshape([2] * num_qubits)
    tensor = np.moveaxis(tensor, qubit, 0).reshape(2, -1)
    tensor = mat @ tensor
    tensor = tensor.reshape([2] + [2] * (num_qubits - 1))
    tensor = np.moveaxis(tensor, 0, qubit)
    return tensor.reshape(-1)


def _apply_cz(state: np.ndarray, q1: int, q2: int, num_qubits: int) -> np.ndarray:
    idx = np.arange(2**num_qubits)
    mask = ((idx >> q1) & 1) & ((idx >> q2) & 1)
    out = state.copy()
    out[mask == 1] *= -1.0
    return out


def _remap_gate_list(
    gate_list: list[dict[str, Any]], window_qubits: tuple[int, ...]
) -> list[dict[str, Any]]:
    mapping = {int(q): idx for idx, q in enumerate(window_qubits)}
    remapped: list[dict[str, Any]] = []
    for gate in gate_list:
        remapped.append(
            {
                "name": gate["name"],
                "act_on": [int(mapping[int(q)]) for q in gate["act_on"]],
                "parametric": bool(gate.get("parametric", gate["name"] == "U3")),
            }
        )
    return remapped


def _dense_local_unitary(
    gate_list: list[dict[str, Any]],
    num_qubits: int,
    params: list[tuple[float, float, float]],
) -> np.ndarray:
    dim = 2**num_qubits
    unitary = np.zeros((dim, dim), dtype=np.complex128)
    for basis_index in range(dim):
        state = np.zeros(dim, dtype=np.complex128)
        state[basis_index] = 1.0 + 0.0j
        param_cursor = 0
        for gate in gate_list:
            if gate["name"] == "U3":
                theta, phi, lam = params[param_cursor]
                state = _apply_single_qubit(
                    state,
                    _u3_matrix(theta, phi, lam),
                    int(gate["act_on"][0]),
                    num_qubits,
                )
                param_cursor += 1
            elif gate["name"] == "CZ":
                state = _apply_cz(
                    state, int(gate["act_on"][0]), int(gate["act_on"][1]), num_qubits
                )
            else:
                raise ValueError(f"Unsupported gate type: {gate['name']}")
        unitary[:, basis_index] = state
    return unitary


def local_non_equivalence_screen(
    original_window_gate_list: list[dict[str, Any]],
    new_window_gate_list: list[dict[str, Any]],
    window_qubits: tuple[int, ...],
    global_seed: int,
    seed_tokens: tuple[Any, ...],
    probe_count: int,
    epsilon: float,
) -> tuple[bool, list[float], list[int]]:
    original_local = _remap_gate_list(original_window_gate_list, window_qubits)
    new_local = _remap_gate_list(new_window_gate_list, window_qubits)
    u3_count, _ = _local_counts(original_local)
    if u3_count != _local_counts(new_local)[0]:
        raise ValueError("Local non-equivalence screen requires matched U3 counts")

    distances: list[float] = []
    seed_schedule: list[int] = []
    for probe_idx in range(int(probe_count)):
        probe_seed = derive_seed(global_seed, "screen_probe", *seed_tokens, int(probe_idx))
        seed_schedule.append(int(probe_seed))
        rng = np.random.default_rng(probe_seed)
        params = [
            tuple(float(x) for x in rng.uniform(0.0, 2.0 * np.pi, size=3))
            for _ in range(u3_count)
        ]
        u_orig = _dense_local_unitary(original_local, len(window_qubits), params)
        u_new = _dense_local_unitary(new_local, len(window_qubits), params)
        distance = 1.0 - (
            float(np.abs(np.trace(np.conjugate(u_orig.T) @ u_new))) / float(2 ** len(window_qubits))
        )
        distances.append(float(distance))

    passed = any(float(distance) >= float(epsilon) for distance in distances)
    return passed, distances, seed_schedule


def _build_equivalence_rows_for_group(
    group_df: pd.DataFrame,
    cfg: V0Config,
    existing_ids: set[str],
    seen_signatures_by_qubit: dict[int, set[tuple[tuple[Any, ...], ...]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if group_df.empty:
        return [], []

    num_qubits = int(group_df["num_qubits"].iloc[0])
    split = str(group_df["split"].iloc[0])
    seen_signatures = seen_signatures_by_qubit.setdefault(num_qubits, set())
    anchors = sorted(group_df.to_dict("records"), key=lambda row: str(row["circuit_id"]))
    anchor_rng = derive_rng(cfg.global_seed, "equivalence_anchors", split, num_qubits)
    anchor_rng.shuffle(anchors)

    derived_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for anchor in anchors:
        gate_list = parse_gate_list(anchor["gate_list_json"])
        candidates = adjacent_commuting_candidates(gate_list)
        if not candidates:
            continue

        candidate_rng = derive_rng(
            cfg.global_seed, "equivalence_candidates", split, num_qubits, anchor["circuit_id"]
        )
        candidate_rng.shuffle(candidates)
        attempts = 0

        for left_idx, right_idx, reason in candidates:
            attempts += 1
            if attempts > MAX_EQUIVALENCE_ATTEMPTS_PER_ANCHOR:
                break
            mutated_gate_list = apply_adjacent_commuting_swap(gate_list, left_idx, right_idx)
            mutated_signature = circuit_signature(mutated_gate_list)
            if mutated_signature in seen_signatures:
                continue
            try:
                validate_circuit(mutated_gate_list, num_qubits)
            except ValueError:
                continue

            child_id = f"{anchor['circuit_id']}_eq_{len(pair_rows):04d}"
            while child_id in existing_ids:
                child_id = f"{anchor['circuit_id']}_eq_{len(pair_rows) + attempts:04d}"
            existing_ids.add(child_id)

            layers = assign_gate_layers(gate_list, num_qubits)
            window_layer_start = min(layers[left_idx], layers[right_idx])
            window_layer_end = max(layers[left_idx], layers[right_idx])
            child_row = build_circuit_row(
                circuit_id=child_id,
                gate_list=mutated_gate_list,
                num_qubits=num_qubits,
                split=split,
                seed_gen=derive_seed(
                    cfg.global_seed, "equivalence_child", split, num_qubits, anchor["circuit_id"], left_idx
                ),
                origin_type="mutation",
                parent_circuit_id=str(anchor["circuit_id"]),
                mutation_op="adjacent_commuting_swap",
                lineage_depth=int(anchor.get("lineage_depth", 0)) + 1,
                derivation_track="equivalence",
                window_qubits_json=json.dumps(
                    sorted(gate_qubits(gate_list[left_idx]) | gate_qubits(gate_list[right_idx])),
                    separators=(",", ":"),
                ),
                window_layer_start=int(window_layer_start),
                window_layer_end=int(window_layer_end),
                window_gate_indices_json=json.dumps(
                    [int(left_idx), int(right_idx)], separators=(",", ":")
                ),
                exp2_cache_json=json.dumps({}, separators=(",", ":")),
            )
            seen_signatures.add(mutated_signature)
            derived_rows.append(child_row)
            pair_rows.append(
                {
                    "pair_id": f"{split}_q{num_qubits}_eq_{len(pair_rows):06d}",
                    "split": split,
                    "num_qubits": num_qubits,
                    "circuit_i_id": str(anchor["circuit_id"]),
                    "circuit_j_id": child_id,
                    "parent_circuit_id": str(anchor["circuit_id"]),
                    "equivalence_op": "adjacent_commuting_swap",
                    "swap_left_index": int(left_idx),
                    "swap_right_index": int(right_idx),
                    "commutation_reason": str(reason),
                    "window_gate_indices_json": json.dumps(
                        [int(left_idx), int(right_idx)], separators=(",", ":")
                    ),
                }
            )
            break

    return derived_rows, pair_rows


def _ranking_attempt_limit(target_accepts: int, base_count: int, cfg: V0Config) -> int:
    return max(int(target_accepts), max(1, int(base_count)) * int(cfg.max_pair_attempt_factor))


def build_group_artifacts(
    group_df: pd.DataFrame,
    cfg: V0Config,
    oracle: Exp2Oracle,
    target_accepts: int,
    existing_ids: set[str],
    seen_signatures_by_qubit: dict[int, set[tuple[tuple[Any, ...], ...]]],
    progress_hook: Callable[[str], None] | None = None,
) -> GroupBuildResult:
    if group_df.empty:
        return GroupBuildResult([], [], [], [], int(target_accepts), 0, 0, {}, {}, 0, 0, 0)

    generated_df = group_df[group_df["origin_type"] == "generated"].copy()
    if generated_df.empty:
        return GroupBuildResult([], [], [], [], int(target_accepts), 0, 0, {}, {}, 0, 0, 0)

    num_qubits = int(generated_df["num_qubits"].iloc[0])
    split = str(generated_df["split"].iloc[0])
    seen_signatures = seen_signatures_by_qubit.setdefault(num_qubits, set())

    equivalence_rows, equivalence_pairs = _build_equivalence_rows_for_group(
        generated_df,
        cfg=cfg,
        existing_ids=existing_ids,
        seen_signatures_by_qubit=seen_signatures_by_qubit,
    )
    if progress_hook is not None:
        progress_hook(
            f"equivalence track produced {len(equivalence_pairs)} pairs from {len(generated_df)} anchors"
        )

    ranking_rows: list[dict[str, Any]] = []
    ranking_derived_rows: list[dict[str, Any]] = []
    accepted = 0
    uncertain = 0
    retry_attempts = 0
    retry_accepted = 0
    retry_exhausted = 0
    tier_accept_counts = {
        _tier_label(qubit_count, layer_count): 0
        for qubit_count, layer_count in cfg.window_tiers_for(num_qubits)
    }
    tier_underfill_counts = {
        _tier_label(qubit_count, layer_count): 0
        for qubit_count, layer_count in cfg.window_tiers_for(num_qubits)
    }

    base_records = sorted(
        generated_df.to_dict("records"), key=lambda row: str(row["circuit_id"])
    )

    for qubit_count, layer_count in cfg.window_tiers_for(num_qubits):
        if accepted >= int(target_accepts):
            break

        tier_label = _tier_label(qubit_count, layer_count)
        accepted_before_tier = accepted
        uncertain_before_tier = uncertain
        anchors = list(base_records)
        anchor_rng = derive_rng(
            cfg.global_seed, "ranking_anchor_order", split, num_qubits, tier_label
        )
        anchor_rng.shuffle(anchors)
        attempts = 0
        attempt_limit = _ranking_attempt_limit(target_accepts, len(anchors), cfg)

        while accepted < int(target_accepts) and attempts < attempt_limit:
            anchor = anchors[attempts % len(anchors)]
            attempts += 1
            if progress_hook is not None and attempts % 25 == 0:
                diagnostics = (
                    oracle.diagnostics_snapshot()
                    if hasattr(oracle, "diagnostics_snapshot")
                    else {}
                )
                progress_hook(
                    f"ranking tier={tier_label} attempts={attempts} "
                    f"accepted_total={accepted}/{int(target_accepts)} "
                    f"uncertain_total={uncertain} "
                    f"runner_builds={diagnostics.get('runner_build_count', 'n/a')} "
                    f"runner_cache_hits={diagnostics.get('runner_cache_hits', 'n/a')} "
                    f"last_backend_device={diagnostics.get('last_backend_device', 'n/a')}"
                )
            anchor_gate_list = parse_gate_list(anchor["gate_list_json"])
            windows = enumerate_wire_convex_windows(
                gate_list=anchor_gate_list,
                num_qubits=num_qubits,
                window_qubits=int(qubit_count),
                window_layers=int(layer_count),
                gate_fraction_cap=cfg.window_gate_fraction_cap_for(num_qubits),
                cz_fraction_cap=cfg.window_cz_fraction_cap,
            )
            if not windows:
                continue

            window_rng = derive_rng(
                cfg.global_seed,
                "ranking_windows",
                split,
                num_qubits,
                tier_label,
                anchor["circuit_id"],
                attempts,
            )
            window_rng.shuffle(windows)
            accepted_this_attempt = False

            for window_index, window in enumerate(windows):
                original_window_gate_list = _window_gate_list(anchor_gate_list, window)
                for rewrite_attempt in range(MAX_RESYNTHESIS_ATTEMPTS_PER_WINDOW):
                    rewrite_rng = derive_rng(
                        cfg.global_seed,
                        "local_resynthesis",
                        split,
                        num_qubits,
                        tier_label,
                        anchor["circuit_id"],
                        window_index,
                        rewrite_attempt,
                    )
                    new_window_gate_list = _generate_local_resynthesis(
                        window=window,
                        original_window_gate_list=original_window_gate_list,
                        num_qubits=num_qubits,
                        rng=rewrite_rng,
                    )
                    if new_window_gate_list is None:
                        continue
                    if circuit_signature(new_window_gate_list) == circuit_signature(
                        original_window_gate_list
                    ):
                        continue

                    passed_screen, distances, screen_seed_schedule = local_non_equivalence_screen(
                        original_window_gate_list=original_window_gate_list,
                        new_window_gate_list=new_window_gate_list,
                        window_qubits=window.qubits,
                        global_seed=cfg.global_seed,
                        seed_tokens=(
                            split,
                            num_qubits,
                            tier_label,
                            anchor["circuit_id"],
                            window_index,
                            rewrite_attempt,
                        ),
                        probe_count=cfg.screen_probe_count,
                        epsilon=cfg.screen_equiv_epsilon,
                    )
                    if not passed_screen:
                        continue

                    mutated_gate_list = _rewrite_window_gate_positions(
                        anchor_gate_list, window, new_window_gate_list
                    )
                    mutated_signature = circuit_signature(mutated_gate_list)
                    if mutated_signature in seen_signatures:
                        continue

                    try:
                        validate_circuit(mutated_gate_list, num_qubits)
                    except ValueError:
                        continue

                    child_id = f"{anchor['circuit_id']}_rank_{len(ranking_rows):04d}"
                    while child_id in existing_ids:
                        child_id = f"{anchor['circuit_id']}_rank_{len(ranking_rows) + rewrite_attempt + 1:04d}"
                    existing_ids.add(child_id)

                    child_row = build_circuit_row(
                        circuit_id=child_id,
                        gate_list=mutated_gate_list,
                        num_qubits=num_qubits,
                        split=split,
                        seed_gen=derive_seed(
                            cfg.global_seed,
                            "ranking_child",
                            split,
                            num_qubits,
                            tier_label,
                            anchor["circuit_id"],
                            window_index,
                            rewrite_attempt,
                        ),
                        origin_type="mutation",
                        parent_circuit_id=str(anchor["circuit_id"]),
                        mutation_op="local_resynthesis",
                        lineage_depth=int(anchor.get("lineage_depth", 0)) + 1,
                        derivation_track="ranking",
                        window_qubits_json=json.dumps(list(window.qubits), separators=(",", ":")),
                        window_layer_start=int(window.layer_start),
                        window_layer_end=int(window.layer_end),
                        window_gate_indices_json=json.dumps(
                            list(window.gate_indices), separators=(",", ":")
                        ),
                        exp2_cache_json=json.dumps({}, separators=(",", ":")),
                    )

                    compare_rng = derive_rng(
                        cfg.global_seed,
                        "pair_bootstrap",
                        split,
                        num_qubits,
                        anchor["circuit_id"],
                        child_id,
                    )
                    result, retry_summary = compare_pair_with_retry(
                        circuit_i=anchor,
                        circuit_j=child_row,
                        gate_list_i=anchor_gate_list,
                        gate_list_j=mutated_gate_list,
                        oracle=oracle,
                        cfg=cfg,
                        rng=compare_rng,
                        allow_retry=True,
                    )
                    if retry_summary.attempted:
                        retry_attempts += 1
                    if retry_summary.accepted:
                        retry_accepted += 1
                    if retry_summary.exhausted:
                        retry_exhausted += 1

                    ranking_derived_rows.append(child_row)
                    ranking_rows.append(
                        {
                            "pair_id": f"{split}_q{num_qubits}_rank_{len(ranking_rows):06d}",
                            "split": split,
                            "num_qubits": num_qubits,
                            "circuit_i_id": str(anchor["circuit_id"]),
                            "circuit_j_id": child_id,
                            "label": int(result.label),
                            "estimated_margin": float(result.estimated_margin),
                            "confidence_score": float(result.confidence_score),
                            "sample_budget_used": int(result.sample_budget_used),
                            "status": str(result.status),
                            "ci_low": float(result.ci_low),
                            "ci_high": float(result.ci_high),
                            "exp2_seed_schedule_json": str(result.seed_schedule_json),
                            "tier_used": tier_label,
                            "parent_circuit_id": str(anchor["circuit_id"]),
                            "window_qubits_json": json.dumps(
                                list(window.qubits), separators=(",", ":")
                            ),
                            "window_layer_start": int(window.layer_start),
                            "window_layer_end": int(window.layer_end),
                            "window_gate_indices_json": json.dumps(
                                list(window.gate_indices), separators=(",", ":")
                            ),
                            "screen_probe_distances_json": json.dumps(
                                [float(x) for x in distances], separators=(",", ":")
                            ),
                            "screen_seed_schedule_json": json.dumps(
                                [int(x) for x in screen_seed_schedule], separators=(",", ":")
                            ),
                            "delta_gate_count": int(anchor["gate_count"])
                            - int(child_row["gate_count"]),
                            "delta_two_qubit_count": int(anchor["two_qubit_count"])
                            - int(child_row["two_qubit_count"]),
                            "delta_depth": int(anchor["depth"]) - int(child_row["depth"]),
                        }
                    )
                    seen_signatures.add(mutated_signature)
                    if result.status == "accepted":
                        accepted += 1
                        tier_accept_counts[tier_label] += 1
                    else:
                        uncertain += 1
                    accepted_this_attempt = True
                    break

                if accepted_this_attempt:
                    break

        if accepted < int(target_accepts):
            tier_underfill_counts[tier_label] = int(target_accepts) - int(accepted)
        if progress_hook is not None:
            progress_hook(
                f"ranking tier={tier_label} attempts={attempts} "
                f"accepted_delta={accepted - accepted_before_tier} "
                f"uncertain_delta={uncertain - uncertain_before_tier} "
                f"accepted_total={accepted}/{int(target_accepts)}"
            )

    return GroupBuildResult(
        updated_source_records=base_records,
        derived_rows=equivalence_rows + ranking_derived_rows,
        ranking_rows=ranking_rows,
        equivalence_rows=equivalence_pairs,
        ranking_target=int(target_accepts),
        ranking_accepted=int(accepted),
        ranking_uncertain=int(uncertain),
        tier_accept_counts=tier_accept_counts,
        tier_underfill_counts=tier_underfill_counts,
        retry_attempts=int(retry_attempts),
        retry_accepted=int(retry_accepted),
        retry_exhausted=int(retry_exhausted),
    )
