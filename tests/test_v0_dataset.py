from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from v0_dataset.circuit import (
    build_circuit_row,
    build_circuit_rows,
    circuit_signature,
    enabled_mutation_operator_map,
    move_cz_one_step,
    mutation_operator_names,
    parse_gate_list,
    swap_adjacent_commuting,
    swap_commuting_u3_cz,
    swap_u3_targets,
    validate_circuit,
)
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle
from v0_dataset.io import load_manifest, read_parquet
from v0_dataset.pairs import compare_pair
from v0_dataset.pipeline import (
    run_baseline,
    run_build_pairs,
    run_estimate_exp2,
    run_generate_circuits,
    run_gold_audit,
    run_split,
    validate_schema,
)


class FakeOracle:
    def get_h_terms(self, circuit_id, gate_list, num_qubits, m):
        if circuit_id == "A":
            if m <= 200:
                return np.array([0.001] * (m // 2), dtype=float)
            return np.array([0.015] * (m // 2), dtype=float)
        return np.array([0.0] * (m // 2), dtype=float)

    def seed_schedule(self, num_qubits, m):
        return list(range(m))


class V0DatasetTests(unittest.TestCase):
    def _mutation_fixture(self) -> list[dict[str, object]]:
        return [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
        ]

    def _assert_core_mutation_changes_adjacency(self, op, seed: int) -> None:
        gate_list = self._mutation_fixture()
        mutated = op(gate_list, np.random.default_rng(seed))

        self.assertIsNotNone(mutated)
        assert mutated is not None
        validate_circuit(mutated, 4)

        original_row = build_circuit_row(
            circuit_id="orig",
            gate_list=gate_list,
            num_qubits=4,
            split="train",
            seed_gen=1,
        )
        mutated_row = build_circuit_row(
            circuit_id="mut",
            gate_list=mutated,
            num_qubits=4,
            split="train",
            seed_gen=2,
            origin_type="mutation",
            parent_circuit_id="orig",
            mutation_op="test",
            lineage_depth=1,
        )

        self.assertNotEqual(circuit_signature(gate_list), circuit_signature(mutated))
        self.assertEqual(original_row["gate_count"], mutated_row["gate_count"])
        self.assertEqual(
            original_row["two_qubit_count"], mutated_row["two_qubit_count"]
        )
        self.assertLessEqual(abs(original_row["depth"] - mutated_row["depth"]), 1)
        self.assertNotEqual(
            original_row["adjacency_matrix_json"], mutated_row["adjacency_matrix_json"]
        )

    def _matched_budget_cfg(self, td: str) -> V0Config:
        return V0Config(
            artifact_root=str(Path(td) / "artifacts"),
            qubits=[4],
            circuits_per_qubit=32,
            gate_count_min=8,
            gate_count_max=12,
            m_tiers=[20, 40, 60],
            bootstrap_iters=100,
            target_accepted_pairs_total=90,
            gold_subset_size=12,
            global_seed=42,
            pair_mode="matched_budget",
            matched_gate_tolerance=0,
            matched_two_qubit_tolerance=0,
            matched_depth_tolerance=1,
            matched_exact_budget_ratio=0.50,
            matched_mutation_ratio=0.30,
            matched_random_ratio=0.20,
            mutation_attempts_per_anchor=8,
            enable_experimental_cz_shift=False,
            allow_mutation_of_mutation=False,
            hard_near_budget_depth_only=True,
        )

    def test_generator_is_deterministic(self):
        rows_a = build_circuit_rows(
            num_qubits=4,
            circuits_per_qubit=10,
            gate_count_min=8,
            gate_count_max=12,
            seed=123,
        )
        rows_b = build_circuit_rows(
            num_qubits=4,
            circuits_per_qubit=10,
            gate_count_min=8,
            gate_count_max=12,
            seed=123,
        )
        self.assertEqual(
            [r["gate_list_json"] for r in rows_a], [r["gate_list_json"] for r in rows_b]
        )

    def test_circuit_validity_and_metadata(self):
        rows = build_circuit_rows(
            num_qubits=5,
            circuits_per_qubit=5,
            gate_count_min=8,
            gate_count_max=10,
            seed=99,
        )
        for row in rows:
            gate_list = parse_gate_list(row["gate_list_json"])
            validate_circuit(gate_list, 5)
            for gate in gate_list:
                if gate["name"] == "CZ":
                    q1, q2 = gate["act_on"]
                    self.assertEqual(abs(q1 - q2), 1)

    def test_generation_handles_run_all_seed_path(self):
        rows = build_circuit_rows(
            num_qubits=6,
            circuits_per_qubit=25,
            gate_count_min=8,
            gate_count_max=40,
            seed=72446,
        )
        self.assertEqual(len(rows), 25)
        for row in rows:
            validate_circuit(parse_gate_list(row["gate_list_json"]), 6)

    def test_core_mutations_preserve_budget_and_change_adjacency(self):
        self._assert_core_mutation_changes_adjacency(swap_adjacent_commuting, seed=5)
        self._assert_core_mutation_changes_adjacency(swap_commuting_u3_cz, seed=7)
        self._assert_core_mutation_changes_adjacency(swap_u3_targets, seed=11)

    def test_cz_shift_is_experimental_only(self):
        self.assertNotIn("move_cz_one_step", mutation_operator_names())
        self.assertIn(
            "move_cz_one_step",
            mutation_operator_names(enable_experimental_cz_shift=True),
        )
        mutated = move_cz_one_step(self._mutation_fixture(), np.random.default_rng(13))
        self.assertIsNotNone(mutated)
        self.assertIn(
            "move_cz_one_step",
            enabled_mutation_operator_map(enable_experimental_cz_shift=True),
        )

    def test_exp2_determinism_and_budget_behavior(self):
        rows = build_circuit_rows(
            num_qubits=4,
            circuits_per_qubit=1,
            gate_count_min=8,
            gate_count_max=8,
            seed=7,
        )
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
        result = compare_pair(
            circuit_i={"circuit_id": "A", "num_qubits": 4},
            circuit_j={"circuit_id": "B", "num_qubits": 4},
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

    def test_matched_budget_pairs_use_hard_pools_only(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._matched_budget_cfg(td)

            run_generate_circuits(cfg)
            run_estimate_exp2(cfg)
            run_split(cfg)
            pairs = run_build_pairs(cfg)
            circuits = read_parquet(cfg.circuits_path)

            validate_schema(circuits, pairs)

            split_by_cid = dict(zip(circuits["circuit_id"], circuits["split"]))
            qubits_by_cid = dict(zip(circuits["circuit_id"], circuits["num_qubits"]))
            gate_counts = dict(zip(circuits["circuit_id"], circuits["gate_count"]))
            two_qubit_counts = dict(
                zip(circuits["circuit_id"], circuits["two_qubit_count"])
            )
            lineage_depth = dict(zip(circuits["circuit_id"], circuits["lineage_depth"]))

            mutation_rows = circuits[circuits["origin_type"] == "mutation"].copy()
            self.assertFalse(mutation_rows.empty)
            for _, row in mutation_rows.iterrows():
                parent_id = row["parent_circuit_id"]
                self.assertIsNotNone(parent_id)
                self.assertEqual(split_by_cid[parent_id], row["split"])
                self.assertEqual(qubits_by_cid[parent_id], int(row["num_qubits"]))
                self.assertEqual(int(row["lineage_depth"]), 1)
                self.assertEqual(lineage_depth[parent_id], 0)
                self.assertTrue(row["mutation_op"])

            accepted = pairs[pairs["status"] == "accepted"]
            self.assertGreater((accepted["split"] == "train").sum(), 0)
            self.assertGreater((accepted["split"] == "test").sum(), 0)

            for _, row in pairs.iterrows():
                self.assertEqual(split_by_cid[row["circuit_i_id"]], row["split"])
                self.assertEqual(split_by_cid[row["circuit_j_id"]], row["split"])
                self.assertEqual(
                    qubits_by_cid[row["circuit_i_id"]], int(row["num_qubits"])
                )
                self.assertEqual(
                    qubits_by_cid[row["circuit_j_id"]], int(row["num_qubits"])
                )
                self.assertEqual(int(row["delta_gate_count"]), 0)
                self.assertEqual(int(row["delta_two_qubit_count"]), 0)
                self.assertLessEqual(abs(int(row["delta_depth"])), 1)

            exact_budget = pairs[pairs["budget_bucket"] == "exact_budget"]
            self.assertFalse(exact_budget.empty)
            for _, row in exact_budget.iterrows():
                self.assertEqual(gate_counts[row["circuit_i_id"]], gate_counts[row["circuit_j_id"]])
                self.assertEqual(
                    two_qubit_counts[row["circuit_i_id"]],
                    two_qubit_counts[row["circuit_j_id"]],
                )
                self.assertEqual(abs(int(row["delta_depth"])), 0)

            random_pairs = pairs[pairs["pair_source"] == "random"]
            self.assertFalse(random_pairs.empty)
            self.assertTrue((random_pairs["budget_bucket"] == "exact_budget").all())

            mutation_pairs = pairs[pairs["pair_source"] == "mutation"]
            self.assertFalse(mutation_pairs.empty)
            self.assertTrue(mutation_pairs["anchor_circuit_id"].notna().all())
            self.assertTrue(mutation_pairs["mutation_op"].notna().all())

    def test_manifest_reports_targets_and_underfill(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._matched_budget_cfg(td)

            run_generate_circuits(cfg)
            run_estimate_exp2(cfg)
            run_split(cfg)
            run_build_pairs(cfg)

            manifest = load_manifest(cfg.manifest_path)
            build_pairs_stage = manifest["stages"]["build-pairs"]
            self.assertIn("target_source_counts_by_group", build_pairs_stage)
            self.assertIn("accepted_source_counts_by_group", build_pairs_stage)
            self.assertIn("underfill_source_counts_by_group", build_pairs_stage)
            self.assertIn("total_underfill", build_pairs_stage)

    def test_baseline_outputs_normalized_structure_features_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._matched_budget_cfg(td)

            run_generate_circuits(cfg)
            run_estimate_exp2(cfg)
            run_split(cfg)
            run_build_pairs(cfg)
            run_gold_audit(cfg)
            metrics = run_baseline(cfg)

            self.assertIn("size_only", metrics)
            self.assertIn("structure_only", metrics)
            self.assertIn("all_features", metrics)
            self.assertIn("diagnostics", metrics)
            self.assertIn("delta_shortcut", metrics["diagnostics"])
            self.assertIn("delta_size", metrics["diagnostics"])

            allowed_structure = {
                "delta_dag_density",
                "delta_dag_in_degree_mean_norm",
                "delta_dag_in_degree_max_norm",
                "delta_dag_out_degree_mean_norm",
                "delta_dag_out_degree_max_norm",
                "delta_layer_width_mean_norm",
                "delta_layer_width_max_norm",
                "delta_path_depth_mean_norm",
                "delta_path_depth_std_norm",
            }
            self.assertEqual(
                set(metrics["structure_only"]["feature_columns"]), allowed_structure
            )

    def test_audit_report_includes_shortcut_diagnostics(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._matched_budget_cfg(td)

            run_generate_circuits(cfg)
            run_estimate_exp2(cfg)
            run_split(cfg)
            run_build_pairs(cfg)
            run_gold_audit(cfg)
            run_baseline(cfg)

            report = Path(cfg.audit_report_path).read_text(encoding="utf-8")
            self.assertIn("Controlled test: matched-budget mode asks whether structure", report)
            self.assertIn("Unresolved pair fraction", report)
            self.assertIn("## Hard-Mode Coverage", report)
            self.assertIn("## Per-Bucket Hard Targets", report)
            self.assertIn("## Baselines", report)
            self.assertIn("## Shortcut Diagnostics", report)
            self.assertIn("Delta shortcut", report)
            self.assertIn("Delta size", report)


if __name__ == "__main__":
    unittest.main()
