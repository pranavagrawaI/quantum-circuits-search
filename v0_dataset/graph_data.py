from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from v0_dataset.circuit import parse_gate_list, validate_circuit


ABLATIONS = ("a0", "a1", "a2", "a3", "a4")
MAX_SPD_BUCKET = 8
UNREACHABLE_SPD_BUCKET = MAX_SPD_BUCKET + 1
LIGHTCONE_HOPS = 3
LIGHTCONE_CLIP = 8.0


FEATURE_NAMES_BY_ABLATION = {
    "a0": ["is_u3", "is_cz"],
    "a1": ["is_u3", "is_cz", "in_degree_norm", "out_degree_norm"],
    "a2": [
        "is_u3",
        "is_cz",
        "in_degree_norm",
        "out_degree_norm",
        "lightcone_qubits_norm",
    ],
    "a3": [
        "is_u3",
        "is_cz",
        "in_degree_norm",
        "out_degree_norm",
        "lightcone_qubits_norm",
        "merge_flag",
    ],
    "a4": [
        "is_u3",
        "is_cz",
        "in_degree_norm",
        "out_degree_norm",
        "lightcone_qubits_norm",
        "merge_flag",
        "cz_distance_adjacent",
        "cz_distance_near",
        "cz_distance_medium",
        "cz_distance_far",
    ],
}


@dataclass(frozen=True)
class GraphRecord:
    circuit_id: str
    num_qubits: int
    x: np.ndarray
    spd: np.ndarray
    feature_names: tuple[str, ...]


def feature_names_for_ablation(ablation: str) -> tuple[str, ...]:
    _validate_ablation(ablation)
    return tuple(FEATURE_NAMES_BY_ABLATION[ablation])


def feature_schema(ablation: str) -> dict[str, Any]:
    names = feature_names_for_ablation(ablation)
    return {
        "ablation": ablation,
        "feature_names": list(names),
        "feature_dim": len(names),
        "max_spd_bucket": MAX_SPD_BUCKET,
        "unreachable_spd_bucket": UNREACHABLE_SPD_BUCKET,
        "lightcone_hops": LIGHTCONE_HOPS,
        "lightcone_clip": LIGHTCONE_CLIP,
    }


def feature_schema_hash(ablation: str) -> str:
    payload = repr(sorted(feature_schema(ablation).items())).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def build_circuit_graph(
    circuit_id: str,
    gate_list_json: str | list[dict[str, Any]],
    num_qubits: int,
    ablation: str,
) -> GraphRecord:
    _validate_ablation(ablation)
    gate_list = parse_gate_list(gate_list_json)
    validate_circuit(gate_list, int(num_qubits))
    if not gate_list:
        raise ValueError(f"Circuit {circuit_id} has no gate nodes")

    edges = _gate_dag_edges(gate_list, int(num_qubits))
    in_degree, out_degree = _degrees(len(gate_list), edges)
    lightcone = _lightcone_qubit_counts(gate_list, edges)
    merge_flags = _merge_flags(gate_list, int(num_qubits))
    distance_buckets = _cz_distance_buckets(gate_list)

    x_parts: list[np.ndarray] = [
        _gate_type_features(gate_list),
    ]
    if ablation in {"a1", "a2", "a3", "a4"}:
        x_parts.append(np.clip(in_degree[:, None] / 2.0, 0.0, 1.0))
        x_parts.append(np.clip(out_degree[:, None] / 2.0, 0.0, 1.0))
    if ablation in {"a2", "a3", "a4"}:
        x_parts.append(np.minimum(lightcone[:, None], LIGHTCONE_CLIP) / LIGHTCONE_CLIP)
    if ablation in {"a3", "a4"}:
        x_parts.append(merge_flags[:, None])
    if ablation == "a4":
        x_parts.append(distance_buckets)

    x = np.concatenate(x_parts, axis=1).astype(np.float32)
    expected_dim = len(FEATURE_NAMES_BY_ABLATION[ablation])
    if x.shape[1] != expected_dim:
        raise RuntimeError(
            f"Feature dim mismatch for {ablation}: got {x.shape[1]}, want {expected_dim}"
        )

    return GraphRecord(
        circuit_id=str(circuit_id),
        num_qubits=int(num_qubits),
        x=x,
        spd=_symmetrized_spd(len(gate_list), edges),
        feature_names=feature_names_for_ablation(ablation),
    )


def build_graphs_from_circuits(
    circuits: pd.DataFrame, ablation: str
) -> dict[str, GraphRecord]:
    required = {"circuit_id", "num_qubits", "gate_list_json"}
    missing = sorted(required - set(circuits.columns))
    if missing:
        raise RuntimeError(f"circuits.parquet missing graph columns: {missing}")
    return {
        str(row["circuit_id"]): build_circuit_graph(
            str(row["circuit_id"]),
            row["gate_list_json"],
            int(row["num_qubits"]),
            ablation,
        )
        for row in circuits.to_dict("records")
    }


def _validate_ablation(ablation: str) -> None:
    if ablation not in ABLATIONS:
        raise ValueError(f"Unsupported ablation {ablation!r}; expected one of {ABLATIONS}")


def _gate_type_features(gate_list: list[dict[str, Any]]) -> np.ndarray:
    x = np.zeros((len(gate_list), 2), dtype=np.float32)
    for idx, gate in enumerate(gate_list):
        if gate["name"] == "U3":
            x[idx, 0] = 1.0
        elif gate["name"] == "CZ":
            x[idx, 1] = 1.0
        else:
            raise ValueError(f"Unsupported gate type: {gate['name']}")
    return x


def _gate_dag_edges(gate_list: list[dict[str, Any]], num_qubits: int) -> list[tuple[int, int]]:
    last_on_qubit: list[int | None] = [None for _ in range(int(num_qubits))]
    edges: set[tuple[int, int]] = set()
    for gate_idx, gate in enumerate(gate_list):
        for qubit in gate["act_on"]:
            q = int(qubit)
            prev = last_on_qubit[q]
            if prev is not None and prev != gate_idx:
                edges.add((prev, gate_idx))
            last_on_qubit[q] = gate_idx
    return sorted(edges)


def _degrees(num_nodes: int, edges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    in_degree = np.zeros(num_nodes, dtype=np.float32)
    out_degree = np.zeros(num_nodes, dtype=np.float32)
    for src, dst in edges:
        out_degree[int(src)] += 1.0
        in_degree[int(dst)] += 1.0
    return in_degree, out_degree


def _lightcone_qubit_counts(
    gate_list: list[dict[str, Any]], edges: list[tuple[int, int]]
) -> np.ndarray:
    forward, backward = _adjacency_lists(len(gate_list), edges)
    counts = np.zeros(len(gate_list), dtype=np.float32)
    for root in range(len(gate_list)):
        visited_nodes: set[int] = set()
        visited_qubits: set[int] = set()
        queue: deque[tuple[int, int]] = deque([(root, 0)])
        while queue:
            node, hop = queue.popleft()
            if node in visited_nodes or hop > LIGHTCONE_HOPS:
                continue
            visited_nodes.add(node)
            visited_qubits.update(int(q) for q in gate_list[node]["act_on"])
            if hop == LIGHTCONE_HOPS:
                continue
            for nxt in forward[node]:
                queue.append((nxt, hop + 1))
            for prev in backward[node]:
                queue.append((prev, hop + 1))
        counts[root] = float(len(visited_qubits))
    return counts


def _merge_flags(gate_list: list[dict[str, Any]], num_qubits: int) -> np.ndarray:
    parent = list(range(int(num_qubits)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    flags = np.zeros(len(gate_list), dtype=np.float32)
    for idx, gate in enumerate(gate_list):
        if gate["name"] != "CZ":
            continue
        q1, q2 = (int(q) for q in gate["act_on"])
        flags[idx] = 1.0 if find(q1) != find(q2) else 0.0
        union(q1, q2)
    return flags


def _cz_distance_buckets(gate_list: list[dict[str, Any]]) -> np.ndarray:
    buckets = np.zeros((len(gate_list), 4), dtype=np.float32)
    for idx, gate in enumerate(gate_list):
        if gate["name"] != "CZ":
            continue
        q1, q2 = sorted(int(q) for q in gate["act_on"])
        bucket = min(max(q2 - q1, 1), 4) - 1
        buckets[idx, bucket] = 1.0
    return buckets


def _adjacency_lists(
    num_nodes: int, edges: list[tuple[int, int]]
) -> tuple[list[list[int]], list[list[int]]]:
    forward: list[list[int]] = [[] for _ in range(num_nodes)]
    backward: list[list[int]] = [[] for _ in range(num_nodes)]
    for src, dst in edges:
        forward[int(src)].append(int(dst))
        backward[int(dst)].append(int(src))
    return forward, backward


def _symmetrized_spd(num_nodes: int, edges: list[tuple[int, int]]) -> np.ndarray:
    forward, backward = _adjacency_lists(num_nodes, edges)
    neighbors = [sorted(set(f + b)) for f, b in zip(forward, backward)]
    dist = np.full(
        (num_nodes, num_nodes), UNREACHABLE_SPD_BUCKET, dtype=np.int64
    )
    for root in range(num_nodes):
        dist[root, root] = 0
        queue: deque[int] = deque([root])
        while queue:
            node = queue.popleft()
            next_dist = int(dist[root, node]) + 1
            if next_dist > MAX_SPD_BUCKET:
                continue
            for nxt in neighbors[node]:
                if dist[root, nxt] <= next_dist:
                    continue
                dist[root, nxt] = next_dist
                queue.append(nxt)
    return dist
