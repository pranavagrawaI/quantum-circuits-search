from __future__ import annotations

from typing import Any

import numpy as np


FEATURE_START = 0
FEATURE_U3 = 1
FEATURE_CZ = 2
FEATURE_END = 3


def _dag_summary_stats(adjacency: np.ndarray, num_qubits: int) -> dict[str, float]:
    num_nodes = int(adjacency.shape[0])
    gate_count = max(1, num_nodes - 2)
    qubit_norm = float(max(1, num_qubits))
    if num_nodes <= 2:
        return {
            "dag_nodes": float(num_nodes),
            "dag_edges": float(int(adjacency.sum())),
            "dag_density": 0.0,
            "dag_in_degree_mean_norm": 0.0,
            "dag_in_degree_max_norm": 0.0,
            "dag_out_degree_mean_norm": 0.0,
            "dag_out_degree_max_norm": 0.0,
            "layer_width_mean_norm": 0.0,
            "layer_width_max_norm": 0.0,
            "path_depth_mean_norm": 0.0,
            "path_depth_std_norm": 0.0,
        }

    gate_slice = slice(1, num_nodes - 1)
    in_degree = adjacency[:, gate_slice].sum(axis=0).astype(np.float64)
    out_degree = adjacency[gate_slice, :].sum(axis=1).astype(np.float64)

    levels = np.zeros(num_nodes, dtype=np.int32)
    for node in range(1, num_nodes):
        parents = np.flatnonzero(adjacency[:, node])
        if len(parents) == 0:
            continue
        levels[node] = int(levels[parents].max()) + 1

    gate_levels = levels[gate_slice]
    if len(gate_levels) > 0:
        _, width_counts = np.unique(gate_levels, return_counts=True)
        layer_width_mean = float(width_counts.mean())
        layer_width_max = float(width_counts.max())
    else:
        layer_width_mean = 0.0
        layer_width_max = 0.0

    depth_norm = float(max(1, int(gate_levels.max()) if len(gate_levels) else 0))
    path_depths = gate_levels.astype(np.float64) / depth_norm if len(gate_levels) else np.array([], dtype=np.float64)

    edges = int(adjacency.sum())
    possible = num_nodes * (num_nodes - 1)
    density = float(edges) / float(possible) if possible > 0 else 0.0
    return {
        "dag_nodes": float(num_nodes),
        "dag_edges": float(edges),
        "dag_density": density,
        "dag_in_degree_mean_norm": (
            float(in_degree.mean()) / float(gate_count) if len(in_degree) else 0.0
        ),
        "dag_in_degree_max_norm": (
            float(in_degree.max()) / float(gate_count) if len(in_degree) else 0.0
        ),
        "dag_out_degree_mean_norm": (
            float(out_degree.mean()) / float(gate_count) if len(out_degree) else 0.0
        ),
        "dag_out_degree_max_norm": (
            float(out_degree.max()) / float(gate_count) if len(out_degree) else 0.0
        ),
        "layer_width_mean_norm": layer_width_mean / qubit_norm,
        "layer_width_max_norm": layer_width_max / qubit_norm,
        "path_depth_mean_norm": float(path_depths.mean()) if len(path_depths) else 0.0,
        "path_depth_std_norm": float(path_depths.std()) if len(path_depths) else 0.0,
    }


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

    return gate_matrix, adjacency.tolist(), _dag_summary_stats(adjacency, num_qubits)
