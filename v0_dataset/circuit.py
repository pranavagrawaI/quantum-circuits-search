from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from v0_dataset.encoding import dag_encode


@dataclass
class CircuitMetadata:
    depth: int
    single_qubit_count: int
    two_qubit_count: int


def nearest_neighbor_edges(num_qubits: int) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(num_qubits - 1)]


def circuit_signature(gate_list: list[dict[str, Any]]) -> tuple[tuple[Any, ...], ...]:
    return tuple((gate["name"], *gate["act_on"]) for gate in gate_list)


def compute_depth_and_counts(
    gate_list: list[dict[str, Any]], num_qubits: int
) -> CircuitMetadata:
    wire_depth = [0] * num_qubits
    single_count = 0
    two_count = 0

    for gate in gate_list:
        if gate["name"] == "U3":
            q = int(gate["act_on"][0])
            wire_depth[q] += 1
            single_count += 1
        elif gate["name"] == "CZ":
            q1, q2 = int(gate["act_on"][0]), int(gate["act_on"][1])
            next_depth = max(wire_depth[q1], wire_depth[q2]) + 1
            wire_depth[q1] = next_depth
            wire_depth[q2] = next_depth
            two_count += 1
        else:
            raise ValueError(f"Unsupported gate type: {gate['name']}")

    return CircuitMetadata(
        depth=max(wire_depth),
        single_qubit_count=single_count,
        two_qubit_count=two_count,
    )


def assign_gate_layers(gate_list: list[dict[str, Any]], num_qubits: int) -> list[int]:
    wire_depth = [0] * num_qubits
    layers: list[int] = []

    for gate in gate_list:
        qubits = [int(q) for q in gate["act_on"]]
        layer = max(wire_depth[q] for q in qubits) + 1
        layers.append(int(layer))
        for q in qubits:
            wire_depth[q] = int(layer)

    return layers


def validate_circuit(gate_list: list[dict[str, Any]], num_qubits: int) -> None:
    if not gate_list:
        raise ValueError("Circuit cannot be empty")

    valid_edges = set(nearest_neighbor_edges(num_qubits))
    touched_qubits: set[int] = set()
    has_parameterized = False

    for gate in gate_list:
        name = gate.get("name")
        act_on = gate.get("act_on")
        if name not in {"U3", "CZ"}:
            raise ValueError(f"Invalid gate name: {name}")
        if not isinstance(act_on, list):
            raise ValueError("Gate act_on must be a list")

        if name == "U3":
            if len(act_on) != 1:
                raise ValueError("U3 must act on exactly one qubit")
            q = int(act_on[0])
            if q < 0 or q >= num_qubits:
                raise ValueError("U3 qubit out of range")
            touched_qubits.add(q)
            has_parameterized = True
        else:
            if len(act_on) != 2:
                raise ValueError("CZ must act on exactly two qubits")
            q1, q2 = int(act_on[0]), int(act_on[1])
            if q1 == q2:
                raise ValueError("CZ qubits must be distinct")
            edge = (min(q1, q2), max(q1, q2))
            if edge not in valid_edges:
                raise ValueError("CZ violates nearest-neighbor constraint")
            touched_qubits.add(q1)
            touched_qubits.add(q2)

    if not has_parameterized:
        raise ValueError("Circuit must contain at least one parameterized gate")
    if len(touched_qubits) < num_qubits:
        raise ValueError("Circuit must touch all qubits at least once")


def _clone_gate_list(gate_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": str(gate["name"]),
            "act_on": [int(q) for q in gate["act_on"]],
            "parametric": bool(gate.get("parametric", gate["name"] == "U3")),
        }
        for gate in gate_list
    ]


def gate_qubits(gate: dict[str, Any]) -> set[int]:
    return {int(q) for q in gate["act_on"]}


def _adjacent_disjoint_indices(
    gate_list: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    out = []
    for idx in range(len(gate_list) - 1):
        if gate_qubits(gate_list[idx]).isdisjoint(gate_qubits(gate_list[idx + 1])):
            out.append((idx, idx + 1))
    return out


def swap_adjacent_commuting(
    gate_list: list[dict[str, Any]], rng: np.random.Generator
) -> list[dict[str, Any]] | None:
    candidates = _adjacent_disjoint_indices(gate_list)
    if not candidates:
        return None

    left_idx, right_idx = candidates[int(rng.integers(0, len(candidates)))]
    mutated = _clone_gate_list(gate_list)
    mutated[left_idx], mutated[right_idx] = mutated[right_idx], mutated[left_idx]
    return mutated


def swap_commuting_u3_cz(
    gate_list: list[dict[str, Any]], rng: np.random.Generator
) -> list[dict[str, Any]] | None:
    candidates = []
    for idx in range(len(gate_list) - 1):
        left = gate_list[idx]
        right = gate_list[idx + 1]
        names = {left["name"], right["name"]}
        if names != {"U3", "CZ"}:
            continue
        if gate_qubits(left).isdisjoint(gate_qubits(right)):
            candidates.append((idx, idx + 1))

    if not candidates:
        return None

    left_idx, right_idx = candidates[int(rng.integers(0, len(candidates)))]
    mutated = _clone_gate_list(gate_list)
    mutated[left_idx], mutated[right_idx] = mutated[right_idx], mutated[left_idx]
    return mutated


def swap_u3_targets(
    gate_list: list[dict[str, Any]], rng: np.random.Generator
) -> list[dict[str, Any]] | None:
    u3_indices = [idx for idx, gate in enumerate(gate_list) if gate["name"] == "U3"]
    candidates = []
    for pos_a in range(len(u3_indices)):
        for pos_b in range(pos_a + 1, len(u3_indices)):
            idx_a = u3_indices[pos_a]
            idx_b = u3_indices[pos_b]
            q_a = int(gate_list[idx_a]["act_on"][0])
            q_b = int(gate_list[idx_b]["act_on"][0])
            if q_a != q_b:
                candidates.append((idx_a, idx_b))

    if not candidates:
        return None

    idx_a, idx_b = candidates[int(rng.integers(0, len(candidates)))]
    mutated = _clone_gate_list(gate_list)
    q_a = int(mutated[idx_a]["act_on"][0])
    q_b = int(mutated[idx_b]["act_on"][0])
    mutated[idx_a]["act_on"] = [q_b]
    mutated[idx_b]["act_on"] = [q_a]
    return mutated


def move_cz_one_step(
    gate_list: list[dict[str, Any]], rng: np.random.Generator
) -> list[dict[str, Any]] | None:
    candidates = []
    for idx, gate in enumerate(gate_list):
        if gate["name"] != "CZ":
            continue
        if idx > 0 and gate_qubits(gate).isdisjoint(gate_qubits(gate_list[idx - 1])):
            candidates.append((idx, idx - 1))
        if idx + 1 < len(gate_list) and gate_qubits(gate).isdisjoint(
            gate_qubits(gate_list[idx + 1])
        ):
            candidates.append((idx, idx + 1))

    if not candidates:
        return None

    cz_idx, swap_idx = candidates[int(rng.integers(0, len(candidates)))]
    mutated = _clone_gate_list(gate_list)
    mutated[cz_idx], mutated[swap_idx] = mutated[swap_idx], mutated[cz_idx]
    return mutated


def mutation_operator_map() -> dict[str, Any]:
    return enabled_mutation_operator_map(enable_experimental_cz_shift=False)


def enabled_mutation_operator_map(
    enable_experimental_cz_shift: bool = False,
) -> dict[str, Any]:
    ops = {
        "swap_adjacent_commuting": swap_adjacent_commuting,
        "swap_commuting_u3_cz": swap_commuting_u3_cz,
        "swap_u3_targets": swap_u3_targets,
    }
    if enable_experimental_cz_shift:
        ops["move_cz_one_step"] = move_cz_one_step
    return ops


def mutation_operator_names(
    enable_experimental_cz_shift: bool = False,
) -> set[str]:
    return set(enabled_mutation_operator_map(enable_experimental_cz_shift))


def _repair_missing_qubits(
    gate_list: list[dict[str, Any]], num_qubits: int, rng: np.random.Generator
) -> None:
    touched = set()
    for gate in gate_list:
        touched.update(int(q) for q in gate["act_on"])

    missing = [q for q in range(num_qubits) if q not in touched]
    if not missing:
        return

    candidate_positions = [
        idx for idx, gate in enumerate(gate_list) if gate["name"] == "U3"
    ]
    if len(candidate_positions) < len(missing):
        candidate_positions.extend(
            idx for idx in range(len(gate_list)) if idx not in candidate_positions
        )
    if len(candidate_positions) < len(missing):
        raise ValueError("Circuit does not have enough gate slots to touch all qubits")

    replacement_positions = [
        int(candidate_positions[idx])
        for idx in rng.permutation(len(candidate_positions))[: len(missing)]
    ]

    for q, pos in zip(missing, replacement_positions):
        gate_list[pos] = {
            "name": "U3",
            "act_on": [int(q)],
            "parametric": True,
        }


def generate_random_circuit(
    num_qubits: int,
    gate_count: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    if gate_count < num_qubits:
        raise ValueError(
            "gate_count must be at least num_qubits to touch all qubits"
        )

    edges = nearest_neighbor_edges(num_qubits)
    gate_list: list[dict[str, Any]] = [
        {"name": "U3", "act_on": [int(q)], "parametric": True}
        for q in range(num_qubits)
    ]

    for _ in range(gate_count - num_qubits):
        gate_type = "U3" if float(rng.random()) < 0.65 else "CZ"
        if gate_type == "U3":
            q = int(rng.integers(0, num_qubits))
            gate_list.append({"name": "U3", "act_on": [q], "parametric": True})
        else:
            edge = edges[int(rng.integers(0, len(edges)))]
            gate_list.append(
                {
                    "name": "CZ",
                    "act_on": [int(edge[0]), int(edge[1])],
                    "parametric": False,
                }
            )

    gate_list = [
        gate_list[int(idx)] for idx in rng.permutation(len(gate_list))
    ]
    _repair_missing_qubits(gate_list, num_qubits, rng)
    validate_circuit(gate_list, num_qubits)
    return gate_list


def build_circuit_row(
    *,
    circuit_id: str,
    gate_list: list[dict[str, Any]],
    num_qubits: int,
    split: str,
    seed_gen: int,
    origin_type: str = "generated",
    parent_circuit_id: str | None = None,
    mutation_op: str | None = None,
    lineage_depth: int = 0,
    derivation_track: str | None = None,
    window_qubits_json: str | None = None,
    window_layer_start: int | None = None,
    window_layer_end: int | None = None,
    window_gate_indices_json: str | None = None,
    exp2_cache_json: str | None = None,
) -> dict[str, Any]:
    validate_circuit(gate_list, num_qubits)
    metadata = compute_depth_and_counts(gate_list, num_qubits)
    param_positions = [
        idx for idx, gate in enumerate(gate_list) if gate["name"] == "U3"
    ]
    gate_matrix, adjacency_matrix, dag_stats = dag_encode(gate_list, num_qubits)

    return {
        "circuit_id": circuit_id,
        "split": split,
        "num_qubits": num_qubits,
        "gate_count": len(gate_list),
        "depth": metadata.depth,
        "single_qubit_count": metadata.single_qubit_count,
        "two_qubit_count": metadata.two_qubit_count,
        "gate_list_json": json.dumps(gate_list, separators=(",", ":")),
        "param_gate_positions_json": json.dumps(
            param_positions, separators=(",", ":")
        ),
        "gate_matrix_json": json.dumps(gate_matrix, separators=(",", ":")),
        "adjacency_matrix_json": json.dumps(adjacency_matrix, separators=(",", ":")),
        "seed_gen": int(seed_gen),
        "origin_type": origin_type,
        "parent_circuit_id": parent_circuit_id,
        "mutation_op": mutation_op,
        "lineage_depth": int(lineage_depth),
        "derivation_track": derivation_track,
        "window_qubits_json": window_qubits_json,
        "window_layer_start": window_layer_start,
        "window_layer_end": window_layer_end,
        "window_gate_indices_json": window_gate_indices_json,
        "exp2_cache_json": exp2_cache_json
        if exp2_cache_json is not None
        else json.dumps({}, separators=(",", ":")),
        **dag_stats,
    }


def build_circuit_rows(
    num_qubits: int,
    circuits_per_qubit: int,
    gate_count_min: int,
    gate_count_max: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)

    rows: list[dict[str, Any]] = []
    seen: set[tuple[tuple[Any, ...], ...]] = set()
    attempts = 0
    max_attempts = circuits_per_qubit * 500

    while len(rows) < circuits_per_qubit:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Failed to generate enough unique circuits for qubit={num_qubits}. "
                f"generated={len(rows)} attempts={attempts}"
            )

        gate_count = int(rng.integers(gate_count_min, gate_count_max + 1))
        gate_list = generate_random_circuit(
            num_qubits=num_qubits, gate_count=gate_count, rng=rng
        )
        signature = circuit_signature(gate_list)
        if signature in seen:
            continue
        seen.add(signature)

        circuit_id = f"q{num_qubits}_{len(rows):04d}"
        rows.append(
            build_circuit_row(
                circuit_id=circuit_id,
                gate_list=gate_list,
                num_qubits=num_qubits,
                split="",
                seed_gen=seed,
                origin_type="generated",
            )
        )

    return rows


def parse_gate_list(gate_list_json: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(gate_list_json, list):
        return gate_list_json
    return json.loads(gate_list_json)
