from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import summarize_graph_runs, train_leakage_baseline
from v0_dataset.graph_data import (
    FEATURE_NAMES_BY_ABLATION,
    build_circuit_graph,
)


def _valid_gates(num_qubits: int) -> list[dict]:
    gates = [
        {"name": "U3", "act_on": [q], "parametric": True}
        for q in range(int(num_qubits))
    ]
    gates.extend(
        [
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
        ]
    )
    return gates


class GraphFeatureTests(unittest.TestCase):
    def test_ablation_feature_dimensions_and_gate_only_nodes(self):
        gates = _valid_gates(4)
        for ablation, feature_names in FEATURE_NAMES_BY_ABLATION.items():
            graph = build_circuit_graph("c0", gates, 4, ablation)
            self.assertEqual(graph.x.shape, (len(gates), len(feature_names)))
            self.assertEqual(graph.spd.shape, (len(gates), len(gates)))
            self.assertEqual(tuple(feature_names), graph.feature_names)

    def test_spd_uses_symmetrized_gate_dag_without_start_end_nodes(self):
        gates = _valid_gates(4)
        graph = build_circuit_graph("c0", gates, 4, "a0")
        cz_01_first = 4
        cz_12 = 5
        cz_01_second = 6
        self.assertEqual(int(graph.spd[cz_01_first, cz_12]), 1)
        self.assertEqual(int(graph.spd[cz_12, cz_01_first]), 1)
        self.assertEqual(int(graph.spd[2, cz_01_second]), 2)

    def test_lightcone_and_merge_features(self):
        gates = _valid_gates(4)
        graph = build_circuit_graph("c0", gates, 4, "a3")
        names = list(graph.feature_names)
        lightcone_idx = names.index("lightcone_qubits_norm")
        merge_idx = names.index("merge_flag")
        self.assertEqual(float(graph.x[4, lightcone_idx]), 3.0 / 8.0)
        self.assertEqual(float(graph.x[4, merge_idx]), 1.0)
        self.assertEqual(float(graph.x[6, merge_idx]), 0.0)

    def test_cz_distance_bucket_is_node_feature(self):
        gates = _valid_gates(4)
        graph = build_circuit_graph("c0", gates, 4, "a4")
        names = list(graph.feature_names)
        adjacent_idx = names.index("cz_distance_adjacent")
        far_bucket_sum = graph.x[:, names.index("cz_distance_near") :].sum(axis=1)
        self.assertEqual(float(graph.x[4, adjacent_idx]), 1.0)
        self.assertEqual(float(far_bucket_sum[0]), 0.0)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
    def test_shuffle_train_labels_preserves_q_bucket_balance(self):
        from v0_dataset.graph_train import _shuffle_train_labels

        pairs = pd.DataFrame(
            {
                "split": ["train"] * 6 + ["val"] * 2,
                "num_qubits": [8, 8, 8, 9, 9, 9, 8, 8],
                "label": [0, 0, 1, 0, 1, 1, 0, 1],
            }
        )
        shuffled = _shuffle_train_labels(pairs, 123)
        for q in [8, 9]:
            before = sorted(
                pairs[(pairs["split"] == "train") & (pairs["num_qubits"] == q)][
                    "label"
                ].tolist()
            )
            after = sorted(
                shuffled[
                    (shuffled["split"] == "train") & (shuffled["num_qubits"] == q)
                ]["label"].tolist()
            )
            self.assertEqual(before, after)
        self.assertEqual(
            pairs[pairs["split"] == "val"]["label"].tolist(),
            shuffled[shuffled["split"] == "val"]["label"].tolist(),
        )

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
    def test_q_holdout_split_mode_assigns_qubits(self):
        from v0_dataset.graph_train import _apply_split_mode

        rows = []
        for q in [4, 5, 6, 7, 8, 9]:
            for label in [0, 1]:
                rows.append(
                    {
                        "split": "train" if q % 2 == 0 else "test",
                        "num_qubits": q,
                        "label": label,
                    }
                )
        out = _apply_split_mode(pd.DataFrame(rows), "q-holdout")
        self.assertEqual(
            set(out[out["split"] == "train"]["num_qubits"].astype(int).unique()),
            {4, 5, 6, 7},
        )
        self.assertEqual(
            set(out[out["split"] == "val"]["num_qubits"].astype(int).unique()),
            {8},
        )
        self.assertEqual(
            set(out[out["split"] == "test"]["num_qubits"].astype(int).unique()),
            {9},
        )
        self.assertIn("original_split", out.columns)

    def test_summary_uses_metrics_history_for_best_epoch(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "runs" / "r1"
            run_dir.mkdir(parents=True)
            (run_dir / "run_manifest.json").write_text(
                json.dumps({"status": "completed"}), encoding="utf-8"
            )
            (run_dir / "config.json").write_text(
                json.dumps(
                    {
                        "split_mode": "q-holdout",
                        "ablation": "a2",
                        "seed": 1,
                        "lr": 3e-4,
                        "shuffle_train_labels_seed": -1,
                    }
                ),
                encoding="utf-8",
            )
            metrics = [
                {
                    "epoch": 1,
                    "by_split": {
                        "train": {"pairs": 4, "auroc": 0.6},
                        "val": {"pairs": 2, "auroc": 0.7},
                        "test": {"pairs": 2, "auroc": 0.8},
                    },
                    "by_split_q": {
                        "val": {"q8": {"auroc": 0.71}},
                        "test": {"q9": {"auroc": 0.81}},
                    },
                },
                {
                    "epoch": 2,
                    "by_split": {
                        "train": {"pairs": 4, "auroc": 0.65},
                        "val": {"pairs": 2, "auroc": 0.75},
                        "test": {"pairs": 2, "auroc": 0.85},
                    },
                    "by_split_q": {
                        "val": {"q8": {"auroc": 0.76}},
                        "test": {"q9": {"auroc": 0.86}},
                    },
                },
            ]
            (run_dir / "metrics.jsonl").write_text(
                "\n".join(json.dumps(row) for row in metrics) + "\n",
                encoding="utf-8",
            )

            rows = summarize_graph_runs._scan_run_root(Path(td) / "runs")
            aggregates = summarize_graph_runs._aggregate_rows(rows)
            self.assertEqual(rows[0]["best_epoch"], 2)
            self.assertEqual(rows[0]["best_val_q8_auroc"], 0.76)
            self.assertEqual(rows[0]["best_test_q9_auroc"], 0.86)
            self.assertEqual(aggregates[0]["runs"], 1)
            self.assertEqual(aggregates[0]["best_test_auroc_mean"], 0.85)

    def test_leakage_baseline_applies_q_holdout_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            circuits = []
            pairs = []
            for q in [4, 5, 6, 7, 8, 9]:
                for suffix in ["a", "b"]:
                    circuits.append(
                        {
                            "circuit_id": f"q{q}_{suffix}",
                            "num_qubits": q,
                            "gate_count": q + 1,
                            "depth": q + 2,
                            "single_qubit_count": q,
                            "two_qubit_count": 1,
                            "dag_nodes": q + 1,
                            "dag_edges": q,
                            "dag_density": 0.1,
                            "dag_in_degree_mean_norm": 0.2,
                            "dag_in_degree_max_norm": 0.3,
                            "dag_out_degree_mean_norm": 0.2,
                            "dag_out_degree_max_norm": 0.3,
                            "layer_width_mean_norm": 0.4,
                            "layer_width_max_norm": 0.5,
                            "path_depth_mean_norm": 0.6,
                            "path_depth_std_norm": 0.1,
                        }
                    )
                for label, left, right in [(1, "a", "b"), (0, "b", "a")]:
                    pairs.append(
                        {
                            "split": "test" if q % 2 else "train",
                            "num_qubits": q,
                            "status": "accepted",
                            "label": label,
                            "circuit_i_id": f"q{q}_{left}",
                            "circuit_j_id": f"q{q}_{right}",
                            "delta_gate_count": 1 if label else -1,
                            "delta_two_qubit_count": 0,
                            "delta_depth": 1 if label else -1,
                        }
                    )

            pd.DataFrame(circuits).to_parquet(root / "circuits.parquet", index=False)
            pd.DataFrame(pairs).to_parquet(root / "ranking_pairs.parquet", index=False)
            df, features = train_leakage_baseline._load_training_frame(
                root, "pair", True, "q-holdout"
            )
            self.assertEqual(features, train_leakage_baseline.PAIR_FEATURES)
            self.assertEqual(
                set(df[df["split"] == "train"]["num_qubits"].astype(int).unique()),
                {4, 5, 6, 7},
            )
            self.assertEqual(
                set(df[df["split"] == "val"]["num_qubits"].astype(int).unique()),
                {8},
            )
            self.assertEqual(
                set(df[df["split"] == "test"]["num_qubits"].astype(int).unique()),
                {9},
            )


@unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
class GraphTrainingSmokeTests(unittest.TestCase):
    def test_one_epoch_checkpoint_and_resume(self):
        from v0_dataset.graph_train import GraphTrainingConfig, run_graph_training

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "artifact"
            root.mkdir()
            circuits = []
            pairs = []
            for split in ["train", "val", "test"]:
                for q in [8, 9]:
                    for suffix in ["a", "b"]:
                        circuits.append(
                            {
                                "circuit_id": f"{split}_q{q}_{suffix}",
                                "split": split,
                                "num_qubits": q,
                                "gate_list_json": json.dumps(
                                    _valid_gates(q), separators=(",", ":")
                                ),
                            }
                        )
                    pairs.extend(
                        [
                            {
                                "pair_id": f"{split}_q{q}_p1",
                                "split": split,
                                "num_qubits": q,
                                "circuit_i_id": f"{split}_q{q}_a",
                                "circuit_j_id": f"{split}_q{q}_b",
                                "label": 1,
                                "estimated_margin": 0.01,
                                "status": "accepted",
                            },
                            {
                                "pair_id": f"{split}_q{q}_p0",
                                "split": split,
                                "num_qubits": q,
                                "circuit_i_id": f"{split}_q{q}_b",
                                "circuit_j_id": f"{split}_q{q}_a",
                                "label": 0,
                                "estimated_margin": -0.01,
                                "status": "accepted",
                            },
                        ]
                    )

            pd.DataFrame(circuits).to_parquet(root / "circuits.parquet", index=False)
            pd.DataFrame(pairs).to_parquet(root / "ranking_pairs.parquet", index=False)
            pd.DataFrame({"pair_id": []}).to_parquet(
                root / "equivalence_pairs.parquet", index=False
            )
            pd.DataFrame({"pair_id": []}).to_parquet(root / "gold_subset.parquet", index=False)

            run_dir = Path(td) / "run"
            cfg = GraphTrainingConfig(
                artifact_root=str(root),
                run_dir=str(run_dir),
                epochs=1,
                batch_size=2,
                eval_batch_size=2,
                hidden_dim=16,
                layers=1,
                heads=4,
                ablation="a3",
                device="cpu",
            )
            result = run_graph_training(cfg)
            self.assertTrue((run_dir / "checkpoints" / "last.pt").exists())
            self.assertTrue((run_dir / "metrics.jsonl").exists())
            self.assertEqual(result["metrics"]["epoch"], 1)

            resume_cfg = GraphTrainingConfig(
                artifact_root=str(root),
                run_dir=str(run_dir),
                resume="auto",
                epochs=2,
                batch_size=2,
                eval_batch_size=2,
                hidden_dim=16,
                layers=1,
                heads=4,
                ablation="a3",
                device="cpu",
            )
            resumed = run_graph_training(resume_cfg)
            self.assertEqual(resumed["metrics"]["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
