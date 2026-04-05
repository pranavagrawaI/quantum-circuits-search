from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from v0_dataset.circuit import (
    assign_gate_layers,
    build_circuit_rows,
    circuit_signature,
    parse_gate_list,
    validate_circuit,
)
from v0_dataset.config import V0Config
from v0_dataset.io import load_manifest, read_parquet
from v0_dataset.pairs import (
    adjacent_commuting_candidates,
    apply_adjacent_commuting_swap,
    compare_pair,
    compare_pair_with_caching,
    enumerate_wire_convex_windows,
    local_non_equivalence_screen,
)
from v0_dataset.pipeline import (
    run_baseline,
    run_build_pairs,
    run_estimate_exp2,
    run_generate_circuits,
    run_gold_audit,
    run_re_audit,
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


class TrackingOracle:
    def __init__(self) -> None:
        self.estimate_calls: list[int] = []

    def estimate_exp2(self, circuit_id, gate_list, num_qubits, m):
        self.estimate_calls.append(int(m))

        class Out:
            def __init__(self, sample_budget: int) -> None:
                self.estimate = float(sample_budget) / 1000.0
                self.stderr = 0.0
                self.sample_count = int(sample_budget)

        return Out(int(m))

    def get_h_terms(self, circuit_id, gate_list, num_qubits, m):
        if int(m) <= 20:
            if circuit_id == "A":
                return np.array([0.001] * (int(m) // 2), dtype=float)
            return np.array([0.0] * (int(m) // 2), dtype=float)
        if circuit_id == "A":
            return np.array([0.02] * (int(m) // 2), dtype=float)
        return np.array([0.0] * (int(m) // 2), dtype=float)

    def seed_schedule(self, num_qubits, m):
        return list(range(int(m)))


class V0DatasetTests(unittest.TestCase):
    def _pipeline_cfg(self, td: str) -> V0Config:
        return V0Config(
            artifact_root=str(Path(td) / "artifacts"),
            qubits=[4],
            circuits_per_qubit=24,
            gate_count_min=12,
            gate_count_max=16,
            m_tiers=[20, 40, 60],
            bootstrap_iters=100,
            target_accepted_pairs_total=12,
            gold_subset_size=8,
            global_seed=42,
        )

    def _commuting_fixture(self) -> list[dict[str, object]]:
        return [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
        ]

    def _window_fixture(self) -> list[dict[str, object]]:
        return [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "U3", "act_on": [3], "parametric": True},
        ]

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

    def test_circuit_validity_and_layer_assignment(self):
        rows = build_circuit_rows(
            num_qubits=5,
            circuits_per_qubit=4,
            gate_count_min=10,
            gate_count_max=12,
            seed=99,
        )
        for row in rows:
            gate_list = parse_gate_list(row["gate_list_json"])
            validate_circuit(gate_list, 5)
            layers = assign_gate_layers(gate_list, 5)
            self.assertEqual(len(layers), len(gate_list))
            self.assertGreaterEqual(max(layers), 1)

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

    def test_equivalence_candidates_are_conservative(self):
        gate_list = self._commuting_fixture()
        candidates = adjacent_commuting_candidates(gate_list)
        candidate_pairs = {(left, right) for left, right, _ in candidates}

        self.assertIn((0, 1), candidate_pairs)
        self.assertIn((1, 2), candidate_pairs)
        self.assertIn((4, 5), candidate_pairs)

        swapped = apply_adjacent_commuting_swap(gate_list, 0, 1)
        validate_circuit(swapped, 4)
        self.assertNotEqual(circuit_signature(gate_list), circuit_signature(swapped))

    def test_wire_convex_windows_respect_budget_caps(self):
        gate_list = self._window_fixture()
        windows = enumerate_wire_convex_windows(
            gate_list=gate_list,
            num_qubits=4,
            window_qubits=2,
            window_layers=2,
            gate_fraction_cap=0.20,
            cz_fraction_cap=0.25,
        )
        self.assertTrue(windows)
        layers = assign_gate_layers(gate_list, 4)
        for window in windows:
            self.assertLessEqual(len(window.gate_indices), int(len(gate_list) * 0.20))
            gate_index_set = set(window.gate_indices)
            for qubit in window.qubits:
                wire_hits = [
                    idx
                    for idx, gate in enumerate(gate_list)
                    if qubit in gate["act_on"] and idx in gate_index_set
                ]
                self.assertTrue(wire_hits)
                self.assertEqual(wire_hits, list(range(min(wire_hits), max(wire_hits) + 1)))
                self.assertGreaterEqual(min(layers[idx] for idx in wire_hits), window.layer_start)
                self.assertLessEqual(max(layers[idx] for idx in wire_hits), window.layer_end)

    def test_local_non_equivalence_screen_is_deterministic(self):
        original = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
        ]
        same = json.loads(json.dumps(original))
        different = [
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
        ]

        passed_same, same_distances, same_schedule = local_non_equivalence_screen(
            original_window_gate_list=original,
            new_window_gate_list=same,
            window_qubits=(0, 1),
            global_seed=7,
            seed_tokens=("pair", "same"),
            probe_count=3,
            epsilon=1e-8,
        )
        self.assertFalse(passed_same)
        self.assertEqual(len(same_distances), 3)
        self.assertEqual(len(same_schedule), 3)

        passed_diff_a, diff_distances_a, diff_schedule_a = local_non_equivalence_screen(
            original_window_gate_list=original,
            new_window_gate_list=different,
            window_qubits=(0, 1),
            global_seed=7,
            seed_tokens=("pair", "diff"),
            probe_count=3,
            epsilon=1e-8,
        )
        passed_diff_b, diff_distances_b, diff_schedule_b = local_non_equivalence_screen(
            original_window_gate_list=original,
            new_window_gate_list=different,
            window_qubits=(0, 1),
            global_seed=7,
            seed_tokens=("pair", "diff"),
            probe_count=3,
            epsilon=1e-8,
        )
        self.assertTrue(passed_diff_a)
        self.assertEqual(diff_distances_a, diff_distances_b)
        self.assertEqual(diff_schedule_a, diff_schedule_b)
        self.assertEqual(passed_diff_a, passed_diff_b)

    def test_compare_pair_with_caching_escalates_on_demand(self):
        oracle = TrackingOracle()
        cfg = V0Config(m_tiers=[20, 40, 60], bootstrap_iters=50, margin_floor=0.005)
        circuit_a = {
            "circuit_id": "A",
            "num_qubits": 4,
            "exp2_cache_json": json.dumps({}, separators=(",", ":")),
        }
        circuit_b = {
            "circuit_id": "B",
            "num_qubits": 4,
            "exp2_cache_json": json.dumps({}, separators=(",", ":")),
        }

        result = compare_pair_with_caching(
            circuit_i=circuit_a,
            circuit_j=circuit_b,
            gate_list_i=[],
            gate_list_j=[],
            oracle=oracle,
            cfg=cfg,
            rng=np.random.default_rng(123),
        )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.sample_budget_used, 40)
        self.assertEqual(oracle.estimate_calls, [20, 20, 40, 40])
        self.assertIn('"20"', circuit_a["exp2_cache_json"])
        self.assertIn('"40"', circuit_a["exp2_cache_json"])
        self.assertNotIn('"60"', circuit_a["exp2_cache_json"])

    def test_pipeline_writes_split_artifacts_and_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._pipeline_cfg(td)

            run_generate_circuits(cfg)
            run_estimate_exp2(cfg)
            run_split(cfg)
            ranking_pairs = run_build_pairs(cfg)

            circuits, ranking_pairs, equivalence_pairs = (
                read_parquet(cfg.circuits_path),
                read_parquet(cfg.ranking_pairs_path),
                read_parquet(cfg.equivalence_pairs_path),
            )
            validate_schema(circuits, ranking_pairs, equivalence_pairs)

            split_by_cid = dict(zip(circuits["circuit_id"], circuits["split"]))
            qubits_by_cid = dict(zip(circuits["circuit_id"], circuits["num_qubits"]))

            self.assertFalse(ranking_pairs.empty)
            self.assertFalse(equivalence_pairs.empty)
            self.assertIn("exp2_cache_json", circuits.columns)
            self.assertTrue((circuits["exp2_cache_json"].notna()).all())

            derived = circuits[circuits["origin_type"] == "mutation"].copy()
            self.assertFalse(derived.empty)
            self.assertTrue(derived["derivation_track"].isin(["ranking", "equivalence"]).all())

            for _, row in ranking_pairs.iterrows():
                self.assertEqual(split_by_cid[row["circuit_i_id"]], row["split"])
                self.assertEqual(split_by_cid[row["circuit_j_id"]], row["split"])
                self.assertEqual(
                    qubits_by_cid[row["circuit_i_id"]], int(row["num_qubits"])
                )
                self.assertEqual(
                    qubits_by_cid[row["circuit_j_id"]], int(row["num_qubits"])
                )
                self.assertTrue(row["screen_probe_distances_json"])
                self.assertTrue(row["screen_seed_schedule_json"])
                self.assertTrue(row["exp2_seed_schedule_json"])
                self.assertTrue(row["tier_used"])

            for _, row in equivalence_pairs.iterrows():
                self.assertEqual(split_by_cid[row["circuit_i_id"]], row["split"])
                self.assertEqual(split_by_cid[row["circuit_j_id"]], row["split"])
                self.assertEqual(
                    qubits_by_cid[row["circuit_i_id"]], int(row["num_qubits"])
                )
                self.assertEqual(
                    qubits_by_cid[row["circuit_j_id"]], int(row["num_qubits"])
                )
                self.assertTrue(row["equivalence_op"])
                self.assertTrue(row["commutation_reason"])

            manifest = load_manifest(cfg.manifest_path)
            build_pairs_stage = manifest["stages"]["build-pairs"]
            self.assertIn("target_counts_by_group", build_pairs_stage)
            self.assertIn("accepted_counts_by_group", build_pairs_stage)
            self.assertIn("tier_accept_counts_by_group", build_pairs_stage)
            self.assertIn("seed_derivation", manifest)

    def test_split_rerun_preserves_parent_split_for_derived_circuits(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._pipeline_cfg(td)

            run_generate_circuits(cfg)
            run_estimate_exp2(cfg)
            run_split(cfg)
            run_build_pairs(cfg)
            circuits_before = read_parquet(cfg.circuits_path)
            split_before = dict(zip(circuits_before["circuit_id"], circuits_before["split"]))

            run_split(cfg)
            circuits_after = read_parquet(cfg.circuits_path)

            derived_after = circuits_after[circuits_after["origin_type"] != "generated"]
            self.assertFalse(derived_after.empty)
            for _, row in derived_after.iterrows():
                parent_id = row["parent_circuit_id"]
                self.assertEqual(row["split"], split_before[parent_id])
                self.assertEqual(row["split"], split_before[row["circuit_id"]])

    def test_ranking_only_audits_and_re_audit_report(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._pipeline_cfg(td)

            run_generate_circuits(cfg)
            run_estimate_exp2(cfg)
            run_split(cfg)
            run_build_pairs(cfg)
            run_gold_audit(cfg)
            metrics = run_baseline(cfg)
            audit_payload = run_re_audit(cfg)

            self.assertIn("size_only", metrics)
            self.assertIn("structure_only", metrics)
            self.assertIn("all_features", metrics)
            self.assertIn("diagnostics", metrics)

            report = Path(cfg.audit_report_path).read_text(encoding="utf-8")
            self.assertIn("Controlled test: matched-budget mode asks whether structure", report)
            self.assertIn("## Pair Labeling", report)
            self.assertIn("## Hard-Mode Coverage", report)
            self.assertIn("## Per-Bucket Hard Targets", report)
            self.assertIn("## Baselines", report)

            re_audit_report = Path(cfg.re_audit_report_path).read_text(encoding="utf-8")
            self.assertIn("# Re-audit Report", re_audit_report)
            self.assertIn("Status changes", re_audit_report)
            self.assertIn("report_path", audit_payload)


if __name__ == "__main__":
    unittest.main()
