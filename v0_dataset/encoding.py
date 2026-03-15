from __future__ import annotations

from typing import Any

import numpy as np


FEATURE_START = 0
FEATURE_U3 = 1
FEATURE_CZ = 2
FEATURE_END = 3


def dag_encode(
    gate_list: list[dict[str, Any]], num_qubits: int
) -> tuple[list[list[float]], list[list[int]], dict[str, float]]:
    num_nodes = len(gate_list) + 2
    start_node = 0
    end_node = num_nodes - 1

    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.int32)
    last_on_qubit = [start_node for _ in range(num_qubits)]

    for gate_idx, gate in enumerate(gate_list, start=1):
        act_on = gate["act_on"]
        if gate["name"] == "U3":
            q = int(act_on[0])
            adjacency[last_on_qubit[q], gate_idx] = 1
            last_on_qubit[q] = gate_idx
        elif gate["name"] == "CZ":
            q1, q2 = int(act_on[0]), int(act_on[1])
            adjacency[last_on_qubit[q1], gate_idx] = 1
            adjacency[last_on_qubit[q2], gate_idx] = 1
            last_on_qubit[q1] = gate_idx
            last_on_qubit[q2] = gate_idx
        else:
            raise ValueError(f"Unsupported gate type for DAG encoding: {gate['name']}")

    for q in range(num_qubits):
        adjacency[last_on_qubit[q], end_node] = 1

    gate_matrix = []
    for node_idx in range(num_nodes):
        feat = [0.0] * (4 + num_qubits)
        if node_idx == start_node:
            feat[FEATURE_START] = 1.0
            for q in range(num_qubits):
                feat[4 + q] = 1.0
        elif node_idx == end_node:
            feat[FEATURE_END] = 1.0
            for q in range(num_qubits):
                feat[4 + q] = 1.0
        else:
            gate = gate_list[node_idx - 1]
            if gate["name"] == "U3":
                feat[FEATURE_U3] = 1.0
                feat[4 + int(gate["act_on"][0])] = 1.0
            elif gate["name"] == "CZ":
                feat[FEATURE_CZ] = 1.0
                feat[4 + int(gate["act_on"][0])] = 1.0
                feat[4 + int(gate["act_on"][1])] = 1.0
            else:
                raise ValueError(
                    f"Unsupported gate type for gate matrix: {gate['name']}"
                )
        gate_matrix.append(feat)

    edges = int(adjacency.sum())
    possible = num_nodes * (num_nodes - 1)
    density = float(edges) / float(possible) if possible > 0 else 0.0
    stats = {
        "dag_nodes": float(num_nodes),
        "dag_edges": float(edges),
        "dag_density": density,
    }

    return gate_matrix, adjacency.tolist(), stats
