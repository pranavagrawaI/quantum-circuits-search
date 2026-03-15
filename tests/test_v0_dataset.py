from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from v0_dataset.circuit import build_circuit_rows, parse_gate_list, validate_circuit
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle
from v0_dataset.pairs import compare_pair
from v0_dataset.pipeline import (
    run_build_pairs,
    run_estimate_exp2,
    run_generate_circuits,
    run_split,
    validate_schema,
)


class FakeOracle:
    def __init__(self) -> None:
        self._schedules = {}

    def get_h_terms(self, circuit_id, gate_list, num_qubits, m):
        if circuit_id == "A":
            if m <= 200:
                return np.array([0.001] * (m // 2), dtype=float)
            return np.array([0.015] * (m // 2), dtype=float)
        if m <= 200:
            return np.array([0.0] * (m // 2), dtype=float)
        return np.array([0.0] * (m // 2), dtype=float)

    def seed_schedule(self, num_qubits, m):
        return list(range(m))


class V0DatasetTests(unittest.TestCase):
    def test_generator_is_deterministic(self):
        rows_a = build_circuit_rows(num_qubits=4, circuits_per_qubit=10, gate_count_min=8, gate_count_max=12, seed=123)
        rows_b = build_circuit_rows(num_qubits=4, circuits_per_qubit=10, gate_count_min=8, gate_count_max=12, seed=123)
        gates_a = [r["gate_list_json"] for r in rows_a]
        gates_b = [r["gate_list_json"] for r in rows_b]
        self.assertEqual(gates_a, gates_b)

    def test_circuit_validity_and_metadata(self):
        rows = build_circuit_rows(num_qubits=5, circuits_per_qubit=5, gate_count_min=8, gate_count_max=10, seed=99)
        for row in rows:
            gate_list = parse_gate_list(row["gate_list_json"])
            validate_circuit(gate_list, 5)
            for gate in gate_list:
                if gate["name"] == "CZ":
                    q1, q2 = gate["act_on"]
                    self.assertEqual(abs(q1 - q2), 1)

    def test_exp2_determinism_and_budget_behavior(self):
        rows = build_circuit_rows(num_qubits=4, circuits_per_qubit=1, gate_count_min=8, gate_count_max=8, seed=7)
        gate_list = json.loads(rows[0]["gate_list_json"])

        oracle = Exp2Oracle(base_seed=31415, max_m=1000, sigma=0.01)
        out_200 = oracle.estimate_exp2("c0", gate_list, 4, 200)
        out_1000 = oracle.estimate_exp2("c0", gate_list, 4, 1000)
        out_1000_b = oracle.estimate_exp2("c0", gate_list, 4, 1000)

        self.assertAlmostEqual(out_1000.estimate, out_1000_b.estimate, places=12)
        self.assertLessEqual(out_1000.stderr, out_200.stderr * 1.5)
        self.assertGreaterEqual(out_1000.sample_count, out_200.sample_count)

    def test_compare_pair_escalation(self):
        rng = np.random.default_rng(11)
        rec_a = {"circuit_id": "A", "num_qubits": 4}
        rec_b = {"circuit_id": "B", "num_qubits": 4}
        result = compare_pair(
            circuit_i=rec_a,
            circuit_j=rec_b,
            gate_list_i=[],
            gate_list_j=[],
            oracle=FakeOracle(),
            m_tiers=[200, 500, 1000],
            confidence=0.95,
            margin_floor=0.005,
            bootstrap_iters=200,
            rng=rng,
        )
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.sample_budget_used, 500)
        self.assertEqual(result.label, 1)

    def test_data_integrity_no_split_leakage_and_schema(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = V0Config(
                artifact_root=str(Path(td) / "artifacts"),
                qubits=[4, 5, 6],
                circuits_per_qubit=20,
                gate_count_min=8,
                gate_count_max=12,
                m_tiers=[20, 40, 60],
                bootstrap_iters=200,
                target_accepted_pairs_total=120,
                global_seed=42,
            )

            circuits = run_generate_circuits(cfg)
            circuits = run_estimate_exp2(cfg)
            circuits = run_split(cfg)
            pairs = run_build_pairs(cfg)

            validate_schema(circuits, pairs)

            split_by_cid = dict(zip(circuits["circuit_id"], circuits["split"]))
            for _, row in pairs.iterrows():
                self.assertEqual(split_by_cid[row["circuit_i_id"]], row["split"])
                self.assertEqual(split_by_cid[row["circuit_j_id"]], row["split"])
                qi = int(circuits[circuits["circuit_id"] == row["circuit_i_id"]]["num_qubits"].iloc[0])
                qj = int(circuits[circuits["circuit_id"] == row["circuit_j_id"]]["num_qubits"].iloc[0])
                self.assertEqual(qi, qj)
                self.assertEqual(qi, int(row["num_qubits"]))


if __name__ == "__main__":
    unittest.main()
