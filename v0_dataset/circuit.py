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


def _repair_missing_qubits(
    gate_list: list[dict[str, Any]], num_qubits: int, rng: np.random.Generator
) -> None:
    touched = set()
    for gate in gate_list:
        touched.update(int(q) for q in gate["act_on"])

    missing = [q for q in range(num_qubits) if q not in touched]
    if not missing:
        return

    u3_positions = [idx for idx, gate in enumerate(gate_list) if gate["name"] == "U3"]
    if not u3_positions:
        u3_positions = list(range(len(gate_list)))

    for q in missing:
        idx = int(rng.integers(0, len(u3_positions)))
        gate_list[u3_positions[idx]] = {
            "name": "U3",
            "act_on": [int(q)],
            "parametric": True,
        }


def generate_random_circuit(
    num_qubits: int,
    gate_count: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    edges = nearest_neighbor_edges(num_qubits)
    gate_list: list[dict[str, Any]] = []

    for _ in range(gate_count):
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

    _repair_missing_qubits(gate_list, num_qubits, rng)
    validate_circuit(gate_list, num_qubits)
    return gate_list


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

        metadata = compute_depth_and_counts(gate_list, num_qubits)
        param_positions = [
            idx for idx, gate in enumerate(gate_list) if gate["name"] == "U3"
        ]
        gate_matrix, adjacency_matrix, dag_stats = dag_encode(gate_list, num_qubits)
        circuit_id = f"q{num_qubits}_{len(rows):04d}"

        rows.append(
            {
                "circuit_id": circuit_id,
                "split": "",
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
                "adjacency_matrix_json": json.dumps(
                    adjacency_matrix, separators=(",", ":")
                ),
                "seed_gen": seed,
                "dag_nodes": dag_stats["dag_nodes"],
                "dag_edges": dag_stats["dag_edges"],
                "dag_density": dag_stats["dag_density"],
            }
        )

    return rows


def parse_gate_list(gate_list_json: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(gate_list_json, list):
        return gate_list_json
    return json.loads(gate_list_json)
