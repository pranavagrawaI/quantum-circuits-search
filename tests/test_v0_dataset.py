from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import scripts.benchmark_exp2_backend as benchmark_module
import scripts.merge_v0_dataset_shards as merge_shards_module
from scripts.build_v0_dataset import build_config
import v0_dataset.exp2 as exp2_module
from v0_dataset.circuit import (
    assign_gate_layers,
    build_circuit_rows,
    circuit_signature,
    parse_gate_list,
    validate_circuit,
)
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle, JaxBackendProbe, TensorFlowGpuProbe
from v0_dataset.io import load_manifest, read_parquet
from v0_dataset.pairs import (
    adjacent_commuting_candidates,
    apply_adjacent_commuting_swap,
    build_group_artifacts,
    compare_pair,
    compare_pair_with_caching,
    compare_pair_with_retry,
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


class RetryOracle:
    def __init__(self, base_terms: list[float], retry_terms: list[float]) -> None:
        self.base_terms = np.array(base_terms, dtype=float)
        self.retry_terms = np.array(retry_terms, dtype=float)
        self.estimate_calls: list[int] = []

    def estimate_exp2(self, circuit_id, gate_list, num_qubits, m):
        self.estimate_calls.append(int(m))
        terms = self.get_h_terms(circuit_id, gate_list, num_qubits, m)

        class Out:
            def __init__(self, values: np.ndarray, sample_budget: int) -> None:
                self.estimate = float(values.mean()) if len(values) else 0.0
                self.stderr = 0.0
                self.sample_count = int(sample_budget)

        return Out(terms, int(m))

    def get_h_terms(self, circuit_id, gate_list, num_qubits, m):
        values = self.base_terms if int(m) <= 20 else self.retry_terms
        if circuit_id == "A":
            return values.copy()
        return np.zeros_like(values)

    def seed_schedule(self, num_qubits, m):
        return list(range(int(m)))


class BatchTrackingExp2Oracle(Exp2Oracle):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.batch_sizes: list[int] = []

    def _sample_probabilities_batch(self, gate_list, num_qubits, seeds, requested_m):
        self.batch_sizes.append(int(len(seeds)))
        return super()._sample_probabilities_batch(
            gate_list, num_qubits, seeds, requested_m
        )


class HybridTrackingExp2Oracle(Exp2Oracle):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.tensor_batches: list[int] = []

    def _sample_probabilities_batch_tensorcircuit(self, gate_list, num_qubits, seeds):
        self.tensor_batches.append(int(len(seeds)))
        return np.stack(
            [
                exp2_module._sample_probabilities_for_seed(
                    gate_list, num_qubits, int(seed)
                )
                for seed in seeds
            ],
            axis=0,
        )


class FakeTensor:
    def __init__(self, device: str) -> None:
        self.device = device


class FakeDeviceContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeTensorFlowProbe:
    float32 = "float32"

    def __init__(self, visible_gpus: list[str], probe_device: str) -> None:
        self._visible_gpus = list(visible_gpus)
        self._probe_device = str(probe_device)

    class _Config:
        def __init__(self, visible_gpus: list[str]) -> None:
            self._visible_gpus = visible_gpus

        def list_physical_devices(self, device_type: str):
            if str(device_type) == "GPU":
                return list(self._visible_gpus)
            return []

    @property
    def config(self):
        return FakeTensorFlowProbe._Config(self._visible_gpus)

    def device(self, _name: str):
        return FakeDeviceContext()

    def constant(self, _value, dtype=None):
        return FakeTensor(self._probe_device)

    def identity(self, tensor):
        return tensor


class FakeTensorFlowProbeError(FakeTensorFlowProbe):
    def constant(self, _value, dtype=None):
        raise RuntimeError("probe failed")


class FakeTensorCircuitRuntime:
    rdtypestr = "float64"

    def __init__(self) -> None:
        self.dtype_calls: list[str] = []
        self.backend = self

    def set_backend(self, _name: str) -> None:
        return None

    def set_dtype(self, dtype_name: str) -> None:
        self.dtype_calls.append(str(dtype_name))

    def vmap(self, fn, vectorized_argnums=0):
        def runner(params):
            return fn(params[0]) if len(params) else fn(params)

        return runner


class FakeTensorFlowRuntime:
    float64 = np.float64

    class TensorSpec:
        def __init__(self, shape, dtype) -> None:
            self.shape = shape
            self.dtype = dtype

    @staticmethod
    def function(fn, input_signature=None, reduce_retracing=False):
        return fn

    @staticmethod
    def map_fn(fn, elems, fn_output_signature=None, parallel_iterations=None):
        outputs = [fn(elem) for elem in elems]
        return np.stack(outputs, axis=0)

    def convert_to_tensor(self, value, dtype=None):
        return np.array(value, dtype=dtype)

    def cast(self, value, dtype=None):
        return np.array(value, dtype=dtype)

    class math:
        @staticmethod
        def real(value):
            return np.real(value)


class FakeTensorFlowNoTracingRuntime(FakeTensorFlowRuntime):
    @staticmethod
    def function(fn, input_signature=None, reduce_retracing=False):
        raise AssertionError("tf.function should not be used in the tensor runner")

    @staticmethod
    def map_fn(fn, elems, fn_output_signature=None, parallel_iterations=None):
        raise AssertionError("tf.map_fn should not be used in the tensor runner")


class BenchmarkOracleStub:
    instances: list["BenchmarkOracleStub"] = []

    def __init__(
        self,
        base_seed,
        max_m,
        sigma,
        backend,
        collect_diagnostics=False,
        tensorcircuit_dtype="complex128",
    ) -> None:
        self.base_seed = int(base_seed)
        self.max_m = int(max_m)
        self.sigma = float(sigma)
        self.backend_name = str(backend)
        self.collect_diagnostics = bool(collect_diagnostics)
        self.tensorcircuit_dtype = str(tensorcircuit_dtype)
        self._cache: dict[tuple[str, int], dict[str, object]] = {}
        self.calls: list[tuple[str, int, int]] = []
        self.build_signatures: set[tuple[tuple[str, tuple[int, ...]], ...]] = set()
        BenchmarkOracleStub.instances.append(self)

    def get_h_terms(self, circuit_id, gate_list, num_qubits, m):
        self.calls.append((str(circuit_id), int(num_qubits), int(m)))
        self.build_signatures.add(
            tuple(
                (str(gate["name"]), tuple(int(q) for q in gate["act_on"]))
                for gate in gate_list
            )
        )
        self._cache[(str(circuit_id), int(num_qubits))] = {"seen": True}
        return np.array([0.25] * (int(m) // 2), dtype=float)

    def diagnostics_snapshot(self):
        build_count = len(self.build_signatures)
        total_calls = len(self.calls)
        return {
            "backend_requested": self.backend_name,
            "backend_selected": self.backend_name,
            "probe_available": True,
            "probe_reason": "ok",
            "tensor_probe_available": True,
            "tensor_probe_reason": "ok",
            "visible_gpus": ["/physical_device:GPU:0"],
            "selected_device": "/device:GPU:0",
            "jax_probe_available": self.backend_name == "jax",
            "jax_probe_reason": "ok (gpu)" if self.backend_name == "jax" else "",
            "jax_visible_devices": ["CudaDevice(id=0)"] if self.backend_name == "jax" else [],
            "jax_selected_device": "CudaDevice(id=0)" if self.backend_name == "jax" else "",
            "jax_default_platform": "gpu" if self.backend_name == "jax" else "",
            "tensorcircuit_dtype": self.tensorcircuit_dtype,
            "runner_build_count": build_count,
            "runner_cache_hits": max(0, total_calls - build_count),
            "runner_build_seconds": 0.25 * build_count,
            "tensor_runner_build_count": build_count,
            "tensor_runner_cache_hits": max(0, total_calls - build_count),
            "tensor_runner_build_seconds": 0.25 * build_count,
            "jax_runner_build_count": build_count if self.backend_name == "jax" else 0,
            "jax_runner_cache_hits": max(0, total_calls - build_count)
            if self.backend_name == "jax"
            else 0,
            "jax_runner_build_seconds": (0.25 * build_count) if self.backend_name == "jax" else 0.0,
            "parameter_batch_seconds": 0.5 * total_calls,
            "backend_execute_seconds": 0.75 * total_calls,
            "tensor_execute_seconds": 0.0 if self.backend_name == "jax" else (0.75 * total_calls),
            "jax_execute_seconds": (0.75 * total_calls) if self.backend_name == "jax" else 0.0,
            "numpy_execute_seconds": 0.0,
            "fallback_to_numpy_count": 0,
            "last_tensor_device": "/device:GPU:0",
            "last_jax_device": "CudaDevice(id=0)" if self.backend_name == "jax" else "",
            "last_backend_device": (
                "CudaDevice(id=0)"
                if self.backend_name == "jax"
                else "/device:GPU:0"
            ),
        }


class V0DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        exp2_module._TENSORFLOW_GPU_PROBE_CACHE = None
        exp2_module._JAX_BACKEND_PROBE_CACHE = None
        BenchmarkOracleStub.instances = []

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
            window_tiers_by_qubits={},
            window_gate_fraction_cap_by_qubits={},
            uncertain_retry_m_tiers_by_qubits={},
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

    def _assert_jax_matches_numpy(
        self,
        gate_list: list[dict[str, object]],
        num_qubits: int,
        dtype: str = "complex128",
        rtol: float = 1e-9,
        atol: float = 1e-9,
    ) -> None:
        oracle_np = Exp2Oracle(base_seed=29, max_m=20, sigma=0.01, backend="numpy")
        oracle_jax = Exp2Oracle(
            base_seed=29,
            max_m=20,
            sigma=0.01,
            backend="jax",
            tensorcircuit_dtype=dtype,
        )

        h_np = oracle_np.get_h_terms(f"jax_ref_np_{num_qubits}_{dtype}", gate_list, num_qubits, 20)
        h_jax = oracle_jax.get_h_terms(
            f"jax_ref_jax_{num_qubits}_{dtype}", gate_list, num_qubits, 20
        )

        np.testing.assert_allclose(h_jax, h_np, rtol=rtol, atol=atol)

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

    def test_config_override_helpers_and_json_round_trip(self):
        cfg = V0Config(
            window_tiers=[(2, 2)],
            window_tiers_by_qubits={5: [(2, 3)]},
            window_gate_fraction_cap_by_qubits={5: 0.3},
            uncertain_retry_m_tiers_by_qubits={5: [5000, 2000, 5000]},
            exp2_pair_backend="hybrid",
            exp2_gold_backend="tensorcircuit",
        )
        self.assertEqual(cfg.window_tiers_for(4), [(2, 2)])
        self.assertEqual(cfg.window_tiers_for(5), [(2, 3)])
        self.assertEqual(cfg.window_gate_fraction_cap_for(4), 0.20)
        self.assertEqual(cfg.window_gate_fraction_cap_for(5), 0.3)
        self.assertEqual(cfg.uncertain_retry_m_tiers_for(4), [])
        self.assertEqual(cfg.uncertain_retry_m_tiers_for(5), [2000, 5000])
        self.assertEqual(cfg.exp2_backend_mode_for("estimate"), "numpy")
        self.assertEqual(cfg.exp2_backend_mode_for("pairs"), "hybrid")
        self.assertEqual(cfg.exp2_backend_mode_for("gold"), "tensorcircuit")
        self.assertEqual(cfg.exp2_backend_for("pairs", 6, 5000), "numpy")
        self.assertEqual(cfg.exp2_backend_for("pairs", 7, 1000), "numpy")
        self.assertEqual(cfg.exp2_backend_for("pairs", 7, 5000), "tensorcircuit")
        self.assertEqual(
            cfg.exp2_backend_policy_for("pairs"),
            {
                "mode": "hybrid",
                "tensor_precision": "complex128",
                "tensorcircuit_min_qubits": 7,
                "tensorcircuit_min_m": 5000,
            },
        )
        self.assertEqual(cfg.max_compare_m, 5000)
        self.assertEqual(V0Config().gate_count_range_for(4), (10, 29))
        self.assertEqual(V0Config().gate_count_range_for(5), (15, 34))
        self.assertEqual(V0Config().gate_count_range_for(8), (30, 49))
        self.assertEqual(
            V0Config(gate_count_min=12, gate_count_max=16).gate_count_range_for(4),
            (12, 16),
        )

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cfg.json"
            cfg.to_json(path)
            loaded = V0Config.from_json(path)

        self.assertEqual(loaded.window_tiers_for(5), [(2, 3)])
        self.assertEqual(loaded.window_gate_fraction_cap_for(5), 0.3)
        self.assertEqual(loaded.uncertain_retry_m_tiers_for(5), [2000, 5000])
        self.assertEqual(loaded.exp2_backend_mode_for("pairs"), "hybrid")

    def test_config_accepts_explicit_jax_stage_backends(self):
        cfg = V0Config(
            exp2_estimate_backend="numpy",
            exp2_pair_backend="jax",
            exp2_gold_backend="jax",
            exp2_reaudit_backend="jax",
        )
        self.assertEqual(cfg.exp2_backend_mode_for("estimate"), "numpy")
        self.assertEqual(cfg.exp2_backend_mode_for("pairs"), "jax")
        self.assertEqual(cfg.exp2_backend_mode_for("gold"), "jax")
        self.assertEqual(cfg.exp2_backend_mode_for("reaudit"), "jax")
        self.assertEqual(cfg.exp2_backend_for("pairs", 9, 5000), "jax")
        self.assertEqual(
            cfg.exp2_backend_policy_for("pairs"),
            {
                "mode": "jax",
                "tensor_precision": "complex128",
            },
        )

    def test_config_rejects_non_explicit_exp2_backend_modes(self):
        with self.assertRaises(ValueError):
            V0Config(exp2_pair_backend="auto")

    def test_build_config_preserves_json_overrides_unless_cli_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "cfg.json"
            V0Config(
                artifact_root=str(Path(td) / "json_artifacts"),
                global_seed=123,
                qubits=[7],
            ).to_json(config_path)

            cfg = build_config(
                Namespace(
                    config_json=str(config_path),
                    artifact_root="",
                    global_seed=None,
                    include_qubit_8=False,
                )
            )
            self.assertEqual(cfg.artifact_root, str(Path(td) / "json_artifacts"))
            self.assertEqual(cfg.global_seed, 123)
            self.assertEqual(cfg.qubits, [7])

            overridden = build_config(
                Namespace(
                    config_json=str(config_path),
                    artifact_root=str(Path(td) / "cli_artifacts"),
                    global_seed=456,
                    include_qubit_8=True,
                )
            )
            self.assertEqual(overridden.artifact_root, str(Path(td) / "cli_artifacts"))
            self.assertEqual(overridden.global_seed, 456)
            self.assertTrue(overridden.include_qubit_8)

    def test_build_group_artifacts_uses_per_qubit_window_policy(self):
        row = {
            "circuit_id": "anchor_q4",
            "split": "train",
            "num_qubits": 4,
            "origin_type": "generated",
            "gate_list_json": json.dumps(self._window_fixture(), separators=(",", ":")),
            "exp2_cache_json": json.dumps({}, separators=(",", ":")),
        }
        observed: list[tuple[int, int, float]] = []

        def fake_enumerate_windows(
            gate_list,
            num_qubits,
            window_qubits,
            window_layers,
            gate_fraction_cap,
            cz_fraction_cap,
        ):
            observed.append((int(window_qubits), int(window_layers), float(gate_fraction_cap)))
            return []

        with patch(
            "v0_dataset.pairs._build_equivalence_rows_for_group",
            return_value=([], []),
        ), patch(
            "v0_dataset.pairs.enumerate_wire_convex_windows",
            side_effect=fake_enumerate_windows,
        ):
            result = build_group_artifacts(
                group_df=pd.DataFrame([row]),
                cfg=V0Config(
                    max_pair_attempt_factor=1,
                    uncertain_retry_m_tiers_by_qubits={},
                ),
                oracle=TrackingOracle(),
                target_accepts=1,
                existing_ids=set(),
                seen_signatures_by_qubit={},
            )

        self.assertEqual(result.ranking_rows, [])
        self.assertEqual(
            observed,
            [(2, 2, 0.35), (2, 3, 0.35), (3, 2, 0.35), (3, 3, 0.35)],
        )

    def test_compare_pair_with_retry_accepts_ci_only_pair(self):
        oracle = RetryOracle(
            base_terms=[0.02] * 6 + [-0.01] * 4,
            retry_terms=([0.02] * 6 + [-0.01] * 4) * 2,
        )
        cfg = V0Config(
            m_tiers=[20],
            bootstrap_iters=5000,
            uncertain_retry_m_tiers_by_qubits={4: [40]},
        )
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

        result, retry_summary = compare_pair_with_retry(
            circuit_i=circuit_a,
            circuit_j=circuit_b,
            gate_list_i=[],
            gate_list_j=[],
            oracle=oracle,
            cfg=cfg,
            rng=np.random.default_rng(123),
            allow_retry=True,
        )

        self.assertTrue(retry_summary.attempted)
        self.assertTrue(retry_summary.accepted)
        self.assertFalse(retry_summary.exhausted)
        self.assertEqual(result.status, "accepted")
        self.assertEqual(result.sample_budget_used, 40)
        self.assertEqual(oracle.estimate_calls, [20, 20, 40, 40])

    def test_compare_pair_with_retry_skips_low_margin_pair(self):
        oracle = RetryOracle(
            base_terms=[0.015] * 5 + [-0.01] * 5,
            retry_terms=([0.02] * 6 + [-0.01] * 4) * 2,
        )
        cfg = V0Config(
            m_tiers=[20],
            bootstrap_iters=5000,
            uncertain_retry_m_tiers_by_qubits={4: [40]},
        )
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

        result, retry_summary = compare_pair_with_retry(
            circuit_i=circuit_a,
            circuit_j=circuit_b,
            gate_list_i=[],
            gate_list_j=[],
            oracle=oracle,
            cfg=cfg,
            rng=np.random.default_rng(123),
            allow_retry=True,
        )

        self.assertFalse(retry_summary.attempted)
        self.assertFalse(retry_summary.accepted)
        self.assertFalse(retry_summary.exhausted)
        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.sample_budget_used, 20)
        self.assertEqual(oracle.estimate_calls, [20, 20])

    def test_exp2_oracle_auto_falls_back_to_numpy_when_tensor_backend_missing(self):
        with patch.object(exp2_module, "tc", None), patch.object(exp2_module, "tf", None):
            exp2_module._TENSORFLOW_GPU_PROBE_CACHE = None
            oracle = Exp2Oracle(base_seed=17, max_m=20, sigma=0.01)
        self.assertEqual(oracle.backend_name, "numpy")
        diag = oracle.diagnostics_snapshot()
        self.assertFalse(diag["probe_available"])
        self.assertEqual(diag["probe_reason"], "numpy backend does not probe accelerators")
        self.assertEqual(diag["last_backend_device"], "cpu")

    def test_tensorflow_gpu_probe_reports_no_visible_gpu(self):
        fake_tf = FakeTensorFlowProbe(visible_gpus=[], probe_device="/device:CPU:0")
        with patch.object(exp2_module, "tc", object()), patch.object(exp2_module, "tf", fake_tf):
            probe = exp2_module.get_tensorflow_gpu_probe(force_refresh=True)
        self.assertFalse(probe.available)
        self.assertEqual(probe.reason, "no visible GPUs")
        self.assertEqual(probe.visible_gpus, ())

    def test_tensorflow_gpu_probe_rejects_cpu_execution(self):
        fake_tf = FakeTensorFlowProbe(
            visible_gpus=["/physical_device:GPU:0"], probe_device="/device:CPU:0"
        )
        with patch.object(exp2_module, "tc", object()), patch.object(exp2_module, "tf", fake_tf):
            probe = exp2_module.get_tensorflow_gpu_probe(force_refresh=True)
        self.assertFalse(probe.available)
        self.assertEqual(probe.reason, "probe op did not execute on GPU")
        self.assertEqual(probe.selected_device, "/device:CPU:0")

    def test_tensorflow_gpu_probe_accepts_gpu_execution(self):
        fake_tf = FakeTensorFlowProbe(
            visible_gpus=["/physical_device:GPU:0"], probe_device="/device:GPU:0"
        )
        with patch.object(exp2_module, "tc", object()), patch.object(exp2_module, "tf", fake_tf):
            probe = exp2_module.get_tensorflow_gpu_probe(force_refresh=True)
        self.assertTrue(probe.available)
        self.assertEqual(probe.reason, "ok")
        self.assertEqual(probe.selected_device, "/device:GPU:0")

    def test_exp2_hybrid_backend_falls_back_when_gpu_probe_fails(self):
        probe = TensorFlowGpuProbe(
            available=False,
            reason="probe op did not execute on GPU",
            visible_gpus=("/physical_device:GPU:0",),
            selected_device="/device:CPU:0",
        )
        with (
            patch.object(exp2_module, "tc", object()),
            patch.object(exp2_module, "tf", object()),
            patch.object(exp2_module, "get_tensorflow_gpu_probe", return_value=probe),
        ):
            oracle = Exp2Oracle(base_seed=17, max_m=20, sigma=0.01, backend="hybrid")
        self.assertEqual(oracle.backend_name, "numpy")
        diag = oracle.diagnostics_snapshot()
        self.assertFalse(diag["tensor_probe_available"])
        self.assertFalse(diag["probe_available"])
        self.assertEqual(diag["probe_reason"], "numpy backend does not probe accelerators")
        self.assertEqual(diag["last_backend_device"], "cpu")

    def test_exp2_hybrid_neutral_diagnostics_follow_selected_backend(self):
        probe = TensorFlowGpuProbe(
            available=True,
            reason="ok",
            visible_gpus=("/physical_device:GPU:0",),
            selected_device="/device:GPU:0",
        )
        gate_list = [{"name": "U3", "act_on": [0], "parametric": True}]

        class TensorOnlyHybridOracle(Exp2Oracle):
            def _sample_probabilities_batch_tensorcircuit(self, gate_list, num_qubits, seeds):
                self._diag_set("last_tensor_device", "/device:GPU:0")
                return np.stack(
                    [
                        exp2_module._sample_probabilities_for_seed(
                            gate_list, num_qubits, int(seed)
                        )
                        for seed in seeds
                    ],
                    axis=0,
                )

        with (
            patch.object(exp2_module, "tc", object()),
            patch.object(exp2_module, "tf", object()),
            patch.object(exp2_module, "get_tensorflow_gpu_probe", return_value=probe),
        ):
            oracle = TensorOnlyHybridOracle(
                base_seed=17,
                max_m=4,
                sigma=0.01,
                backend="hybrid",
                hybrid_min_qubits=1,
                hybrid_min_m=4,
            )
            oracle.get_h_terms("hybrid_numpy", gate_list, 1, 2)
            low_diag = oracle.diagnostics_snapshot()
            oracle.get_h_terms("hybrid_tensor", gate_list, 1, 4)
            high_diag = oracle.diagnostics_snapshot()

        self.assertEqual(low_diag["backend_selected"], "numpy")
        self.assertFalse(low_diag["probe_available"])
        self.assertEqual(low_diag["probe_reason"], "numpy backend does not probe accelerators")
        self.assertEqual(low_diag["last_backend_device"], "cpu")
        self.assertEqual(high_diag["backend_selected"], "tensorcircuit")
        self.assertTrue(high_diag["probe_available"])
        self.assertEqual(high_diag["probe_reason"], "ok")
        self.assertEqual(high_diag["last_backend_device"], "/device:GPU:0")

    def test_exp2_tensorcircuit_backend_raises_when_gpu_probe_fails(self):
        probe = TensorFlowGpuProbe(
            available=False,
            reason="GPU probe op failed: broken",
            visible_gpus=("/physical_device:GPU:0",),
            selected_device="",
        )
        with (
            patch.object(exp2_module, "tc", object()),
            patch.object(exp2_module, "tf", object()),
            patch.object(exp2_module, "get_tensorflow_gpu_probe", return_value=probe),
        ):
            with self.assertRaisesRegex(RuntimeError, "GPU probe failed: GPU probe op failed: broken"):
                Exp2Oracle(
                    base_seed=17, max_m=20, sigma=0.01, backend="tensorcircuit"
                )

    def test_exp2_jax_backend_raises_when_jax_missing(self):
        probe = JaxBackendProbe(
            available=False,
            reason="jax unavailable",
            visible_devices=(),
            selected_device="",
            default_platform="",
        )
        with (
            patch.object(exp2_module, "jax", None),
            patch.object(exp2_module, "jnp", None),
            patch.object(exp2_module, "get_jax_backend_probe", return_value=probe),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "jax backend requested but unavailable: jax unavailable"
            ):
                Exp2Oracle(base_seed=17, max_m=20, sigma=0.01, backend="jax")

    def test_exp2_tensorcircuit_dtype_validation_rejects_unknown_value(self):
        with self.assertRaisesRegex(ValueError, "Unsupported TensorCircuit dtype"):
            Exp2Oracle(
                base_seed=17,
                max_m=20,
                sigma=0.01,
                backend="numpy",
                tensorcircuit_dtype="complex16",
            )

    def test_exp2_tensorcircuit_dtype_is_plumbed_to_runtime(self):
        probe = TensorFlowGpuProbe(
            available=True,
            reason="ok",
            visible_gpus=("/physical_device:GPU:0",),
            selected_device="/device:GPU:0",
        )
        fake_tc = FakeTensorCircuitRuntime()
        fake_tf = FakeTensorFlowRuntime()

        class DtypeTrackingOracle(Exp2Oracle):
            def _build_tensorcircuit_runner(self, gate_list, num_qubits):
                def runner(param_batch):
                    batch = len(param_batch)
                    return np.tile(
                        np.array([[0.6, 0.4]], dtype=np.float64), (batch, 1)
                    )

                return runner

        with (
            patch.object(exp2_module, "tc", fake_tc),
            patch.object(exp2_module, "tf", fake_tf),
            patch.object(exp2_module, "get_tensorflow_gpu_probe", return_value=probe),
        ):
            oracle = DtypeTrackingOracle(
                base_seed=17,
                max_m=2,
                sigma=0.01,
                backend="tensorcircuit",
                tensorcircuit_dtype="complex64",
                collect_diagnostics=True,
            )
            oracle.get_h_terms(
                "dtype",
                [{"name": "U3", "act_on": [0], "parametric": True}],
                1,
                2,
            )

        self.assertEqual(fake_tc.dtype_calls, ["complex64"])
        self.assertEqual(
            oracle.diagnostics_snapshot()["tensorcircuit_dtype"], "complex64"
        )

    def test_exp2_diagnostics_track_tensor_build_cache_and_fallback(self):
        probe = TensorFlowGpuProbe(
            available=True,
            reason="ok",
            visible_gpus=("/physical_device:GPU:0",),
            selected_device="/device:GPU:0",
        )
        gate_list = [{"name": "U3", "act_on": [0], "parametric": True}]

        class DiagnosticsOracle(Exp2Oracle):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fail_once = True

            def _build_tensorcircuit_runner(self, gate_list, num_qubits):
                def runner(param_batch):
                    batch = len(param_batch)
                    return np.tile(
                        np.array([[0.6, 0.4]], dtype=np.float64), (batch, 1)
                    )

                return runner

            def _sample_probabilities_batch_tensorcircuit(
                self, gate_list, num_qubits, seeds
            ):
                if self.fail_once:
                    self.fail_once = False
                    raise RuntimeError("boom")
                return super()._sample_probabilities_batch_tensorcircuit(
                    gate_list, num_qubits, seeds
                )

        fake_tc = FakeTensorCircuitRuntime()
        fake_tf = FakeTensorFlowRuntime()
        with (
            patch.object(exp2_module, "tc", fake_tc),
            patch.object(exp2_module, "tf", fake_tf),
            patch.object(exp2_module, "get_tensorflow_gpu_probe", return_value=probe),
        ):
            fallback_oracle = DiagnosticsOracle(
                base_seed=17,
                max_m=4,
                sigma=0.01,
                backend="hybrid",
                hybrid_min_qubits=1,
                hybrid_min_m=2,
                collect_diagnostics=True,
            )
            fallback_oracle.get_h_terms("fallback", gate_list, 1, 2)
            fallback_diag = fallback_oracle.diagnostics_snapshot()

            tensor_oracle = DiagnosticsOracle(
                base_seed=18,
                max_m=4,
                sigma=0.01,
                backend="tensorcircuit",
                collect_diagnostics=True,
            )
            tensor_oracle.fail_once = False
            tensor_oracle.get_h_terms("tensor", gate_list, 1, 2)
            tensor_oracle.get_h_terms("tensor2", gate_list, 1, 2)
            tensor_diag = tensor_oracle.diagnostics_snapshot()

        self.assertEqual(fallback_diag["fallback_to_numpy_count"], 1)
        self.assertGreater(fallback_diag["numpy_execute_seconds"], 0.0)
        self.assertEqual(fallback_diag["runner_build_count"], 0)
        self.assertEqual(fallback_diag["last_backend_device"], "cpu")
        self.assertEqual(tensor_diag["tensor_runner_build_count"], 1)
        self.assertEqual(tensor_diag["runner_build_count"], 1)
        self.assertGreaterEqual(tensor_diag["tensor_runner_cache_hits"], 1)
        self.assertGreaterEqual(tensor_diag["runner_cache_hits"], 1)
        self.assertIn(tensor_diag["last_tensor_device"], {"", "cpu"})
        self.assertIn(tensor_diag["last_backend_device"], {"", "cpu"})

    def test_exp2_tensor_runner_uses_tensorcircuit_vmap(self):
        probe = TensorFlowGpuProbe(
            available=True,
            reason="ok",
            visible_gpus=("/physical_device:GPU:0",),
            selected_device="/device:GPU:0",
        )

        class VmapTrackingTensorCircuitRuntime:
            rdtypestr = "float64"

            def __init__(self) -> None:
                self.dtype_calls: list[str] = []
                self.vmap_calls: list[int] = []
                self.backend = self

            def set_backend(self, _name: str) -> None:
                return None

            def set_dtype(self, dtype_name: str) -> None:
                self.dtype_calls.append(str(dtype_name))

            def vmap(self, fn, vectorized_argnums=0):
                self.vmap_calls.append(int(vectorized_argnums))

                def runner(params):
                    return np.stack([fn(param) for param in params], axis=0)

                return runner

            class Circuit:
                def __init__(self, _num_qubits: int) -> None:
                    return None

                def u(self, _qubit: int, theta, phi, lbd) -> None:
                    self._prob = np.array(
                        [float(theta + phi + lbd), float(theta - phi - lbd)],
                        dtype=np.float64,
                    )

                def cz(self, _q0: int, _q1: int) -> None:
                    return None

                def probability(self):
                    return self._prob

        fake_tc = VmapTrackingTensorCircuitRuntime()
        fake_tf = FakeTensorFlowNoTracingRuntime()
        with (
            patch.object(exp2_module, "tc", fake_tc),
            patch.object(exp2_module, "tf", fake_tf),
            patch.object(exp2_module, "get_tensorflow_gpu_probe", return_value=probe),
        ):
            oracle = Exp2Oracle(
                base_seed=17,
                max_m=2,
                sigma=0.01,
                backend="tensorcircuit",
            )
            oracle.get_h_terms(
                "vmapped",
                [{"name": "U3", "act_on": [0], "parametric": True}],
                1,
                2,
            )

        self.assertEqual(fake_tc.vmap_calls, [0])

    def test_exp2_batch_sampling_matches_sequential_reference_on_q4(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
        ]
        oracle = Exp2Oracle(base_seed=29, max_m=20, sigma=0.01, backend="numpy")
        terms = oracle.get_h_terms("q4_ref", gate_list, 4, 20)
        seeds = np.array(oracle.seed_schedule(4, 20), dtype=np.int64)

        sequential_probs = np.stack(
            [
                exp2_module._sample_probabilities_for_seed(gate_list, 4, int(seed))
                for seed in seeds
            ],
            axis=0,
        )
        expected_terms = exp2_module._linear_time_mmd_terms(
            sequential_probs, oracle._uniform_samples[4][:20], oracle.sigma
        )

        np.testing.assert_allclose(terms, expected_terms, rtol=0.0, atol=0.0)

    def test_exp2_oracle_only_batches_missing_samples_when_tier_escalates(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
        ]
        oracle = BatchTrackingExp2Oracle(
            base_seed=31, max_m=40, sigma=0.01, backend="numpy"
        )

        oracle.get_h_terms("tiered", gate_list, 4, 20)
        oracle.get_h_terms("tiered", gate_list, 4, 40)

        self.assertEqual(oracle.batch_sizes, [20, 20])
        self.assertNotIn("x_samples", oracle._cache[("tiered", 4)])
        self.assertEqual(len(oracle._cache[("tiered", 4)]["h_terms"]), 20)

    def test_exp2_hybrid_backend_switches_on_requested_tier(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [6], "parametric": True},
        ]
        numpy_batches: list[int] = []
        original_numpy = exp2_module._sample_probabilities_for_seeds_numpy

        def record_numpy(gates, qubits, seeds):
            numpy_batches.append(int(len(seeds)))
            return original_numpy(gates, qubits, seeds)

        with (
            patch.object(exp2_module, "tc", object()),
            patch.object(exp2_module, "tf", object()),
            patch.object(
                exp2_module,
                "get_tensorflow_gpu_probe",
                return_value=TensorFlowGpuProbe(
                    available=True,
                    reason="ok",
                    visible_gpus=("/physical_device:GPU:0",),
                    selected_device="/device:GPU:0",
                ),
            ),
            patch.object(
                exp2_module,
                "_sample_probabilities_for_seeds_numpy",
                side_effect=record_numpy,
            ),
        ):
            oracle = HybridTrackingExp2Oracle(
                base_seed=31,
                max_m=40,
                sigma=0.01,
                backend="hybrid",
                hybrid_min_qubits=7,
                hybrid_min_m=40,
            )

            oracle.get_h_terms("hybrid_switch", gate_list, 7, 20)
            oracle.get_h_terms("hybrid_switch", gate_list, 7, 40)

        self.assertEqual(numpy_batches, [20])
        self.assertEqual(oracle.tensor_batches, [20])

    @unittest.skipUnless(
        exp2_module.tc is not None
        and exp2_module.tf is not None
        and exp2_module.get_tensorflow_gpu_probe().available,
        "tensorcircuit GPU backend unavailable",
    )
    def test_exp2_tensorcircuit_backend_smoke(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
        ]
        oracle = Exp2Oracle(base_seed=7, max_m=20, sigma=0.01, backend="tensorcircuit")

        out = oracle.estimate_exp2("tc_smoke", gate_list, 2, 20)

        self.assertEqual(oracle.backend_name, "tensorcircuit")
        self.assertEqual(out.sample_count, 20)
        self.assertTrue(np.isfinite(out.estimate))
        self.assertTrue(np.isfinite(out.stderr))

    @unittest.skipUnless(
        exp2_module.tc is not None
        and exp2_module.tf is not None
        and exp2_module.get_tensorflow_gpu_probe().available,
        "tensorcircuit GPU backend unavailable",
    )
    def test_exp2_tensorcircuit_matches_numpy_reference_on_q4(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
        ]
        oracle_np = Exp2Oracle(base_seed=29, max_m=20, sigma=0.01, backend="numpy")
        oracle_tc = Exp2Oracle(
            base_seed=29, max_m=20, sigma=0.01, backend="tensorcircuit"
        )

        h_np = oracle_np.get_h_terms("q4_tc_ref", gate_list, 4, 20)
        h_tc = oracle_tc.get_h_terms("q4_tc_ref", gate_list, 4, 20)

        np.testing.assert_allclose(h_tc, h_np, rtol=1e-9, atol=1e-9)

    @unittest.skipUnless(
        exp2_module.tc is not None
        and exp2_module.tf is not None
        and exp2_module.get_tensorflow_gpu_probe().available,
        "tensorcircuit GPU backend unavailable",
    )
    def test_exp2_tensorcircuit_complex64_matches_numpy_reference_on_q4(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
        ]
        oracle_np = Exp2Oracle(base_seed=29, max_m=20, sigma=0.01, backend="numpy")
        oracle_tc = Exp2Oracle(
            base_seed=29,
            max_m=20,
            sigma=0.01,
            backend="tensorcircuit",
            tensorcircuit_dtype="complex64",
        )

        h_np = oracle_np.get_h_terms("q4_tc_ref_c64", gate_list, 4, 20)
        h_tc = oracle_tc.get_h_terms("q4_tc_ref_c64", gate_list, 4, 20)

        np.testing.assert_allclose(h_tc, h_np, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(
        exp2_module.tc is not None
        and exp2_module.tf is not None
        and exp2_module.get_tensorflow_gpu_probe().available,
        "tensorcircuit GPU backend unavailable",
    )
    def test_exp2_tensorcircuit_matches_numpy_reference_on_q6(self):
        gate_list = [
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
        ]
        oracle_np = Exp2Oracle(base_seed=29, max_m=20, sigma=0.01, backend="numpy")
        oracle_tc = Exp2Oracle(
            base_seed=29, max_m=20, sigma=0.01, backend="tensorcircuit"
        )

        h_np = oracle_np.get_h_terms("q6_tc_ref", gate_list, 6, 20)
        h_tc = oracle_tc.get_h_terms("q6_tc_ref", gate_list, 6, 20)

        np.testing.assert_allclose(h_tc, h_np, rtol=1e-9, atol=1e-9)

    @unittest.skipUnless(
        exp2_module.tc is not None
        and exp2_module.tf is not None
        and exp2_module.get_tensorflow_gpu_probe().available,
        "tensorcircuit GPU backend unavailable",
    )
    def test_exp2_tensorcircuit_complex64_matches_numpy_reference_on_q7(self):
        gate_list = [
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "CZ", "act_on": [5, 6], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [5, 6], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "CZ", "act_on": [3, 4], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [6], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "CZ", "act_on": [3, 4], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [6], "parametric": True},
        ]
        oracle_np = Exp2Oracle(base_seed=29, max_m=20, sigma=0.01, backend="numpy")
        oracle_tc = Exp2Oracle(
            base_seed=29,
            max_m=20,
            sigma=0.01,
            backend="tensorcircuit",
            tensorcircuit_dtype="complex64",
        )

        h_np = oracle_np.get_h_terms("q7_tc_ref_c64", gate_list, 7, 20)
        h_tc = oracle_tc.get_h_terms("q7_tc_ref_c64", gate_list, 7, 20)

        np.testing.assert_allclose(h_tc, h_np, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(
        exp2_module.jax is not None and exp2_module.jnp is not None,
        "jax backend unavailable",
    )
    def test_exp2_jax_complex128_matches_numpy_reference_on_q4(self):
        self._assert_jax_matches_numpy(
            gate_list=self._commuting_fixture(),
            num_qubits=4,
            dtype="complex128",
            rtol=1e-9,
            atol=1e-9,
        )

    @unittest.skipUnless(
        exp2_module.jax is not None and exp2_module.jnp is not None,
        "jax backend unavailable",
    )
    def test_exp2_jax_complex64_matches_numpy_reference_on_q4(self):
        self._assert_jax_matches_numpy(
            gate_list=self._commuting_fixture(),
            num_qubits=4,
            dtype="complex64",
            rtol=1e-5,
            atol=1e-6,
        )

    @unittest.skipUnless(
        exp2_module.jax is not None and exp2_module.jnp is not None,
        "jax backend unavailable",
    )
    def test_exp2_jax_matches_numpy_reference_on_q6(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [3, 4], "parametric": False},
            {"name": "U3", "act_on": [5], "parametric": True},
        ]
        self._assert_jax_matches_numpy(
            gate_list=gate_list,
            num_qubits=6,
            dtype="complex128",
            rtol=1e-9,
            atol=1e-9,
        )

    @unittest.skipUnless(
        exp2_module.jax is not None and exp2_module.jnp is not None,
        "jax backend unavailable",
    )
    def test_exp2_jax_matches_numpy_reference_on_q7(self):
        gate_list = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [6], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [3, 4], "parametric": False},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [5, 6], "parametric": False},
        ]
        self._assert_jax_matches_numpy(
            gate_list=gate_list,
            num_qubits=7,
            dtype="complex128",
            rtol=1e-9,
            atol=1e-9,
        )

    @unittest.skipUnless(
        exp2_module.jax is not None and exp2_module.jnp is not None,
        "jax backend unavailable",
    )
    def test_exp2_jax_runner_cache_reuses_same_padded_shape(self):
        gate_list_a = [
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
        ]
        gate_list_b = [
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
        ]

        class CacheTrackingOracle(Exp2Oracle):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.build_calls: list[tuple[int, int, int]] = []

            def _build_jax_generic_runner(
                self, num_qubits, padded_gate_count, batch_size
            ):
                self.build_calls.append(
                    (int(num_qubits), int(padded_gate_count), int(batch_size))
                )

                def runner(op_codes, q0, q1, param_offsets, param_batch):
                    batch = len(param_batch)
                    return np.tile(
                        np.array([[0.6, 0.2, 0.1, 0.1]], dtype=np.float64),
                        (batch, 1),
                    )

                return runner

        oracle = CacheTrackingOracle(
            base_seed=17,
            max_m=4,
            sigma=0.01,
            backend="jax",
            collect_diagnostics=True,
        )

        oracle.get_h_terms("jax_cache_a", gate_list_a, 2, 2)
        oracle.get_h_terms("jax_cache_b", gate_list_b, 2, 2)
        oracle.get_h_terms("jax_cache_c", gate_list_a, 2, 4)
        diag = oracle.diagnostics_snapshot()

        self.assertEqual(oracle.build_calls, [(2, 2, 2), (2, 2, 4)])
        self.assertEqual(diag["jax_runner_build_count"], 2)
        self.assertEqual(diag["runner_build_count"], 2)
        self.assertGreaterEqual(diag["jax_runner_cache_hits"], 1)
        self.assertGreaterEqual(diag["runner_cache_hits"], 1)

    def test_benchmark_same_circuit_case_reports_diagnostics(self):
        BenchmarkOracleStub.instances = []
        circuits = [
            (
                "bench_same",
                [{"name": "U3", "act_on": [0], "parametric": True}],
            )
        ]
        with (
            patch.object(
                benchmark_module, "build_benchmark_circuits", return_value=circuits
            ),
            patch.object(benchmark_module, "Exp2Oracle", BenchmarkOracleStub),
        ):
            row = benchmark_module.benchmark_case(
                backend="tensorcircuit",
                num_qubits=1,
                m=20,
                repeats=2,
                warmups=1,
                global_seed=123,
                sigma=0.01,
                case_mode="same-circuit",
                distinct_circuits=5,
                collect_diagnostics=True,
                tensorcircuit_dtype="complex64",
            )

        self.assertEqual(row["case_mode"], "same-circuit")
        self.assertEqual(row["distinct_circuits"], 1)
        self.assertEqual(row["tensorcircuit_dtype"], "complex64")
        self.assertIn("probe_available", row)
        self.assertIn("probe_reason", row)
        self.assertIn("runner_build_seconds", row)
        self.assertIn("tensor_runner_build_seconds", row)
        self.assertIn("parameter_batch_seconds", row)
        self.assertIn("backend_execute_seconds", row)
        self.assertGreater(row["parameter_batch_seconds"], 0.0)
        self.assertGreater(row["backend_execute_seconds"], 0.0)
        self.assertEqual(BenchmarkOracleStub.instances[-1].tensorcircuit_dtype, "complex64")

    def test_benchmark_many_circuits_case_uses_requested_count(self):
        BenchmarkOracleStub.instances = []
        circuits = [
            (f"bench_{idx}", [{"name": "U3", "act_on": [0], "parametric": True}])
            for idx in range(3)
        ]
        with (
            patch.object(
                benchmark_module, "build_benchmark_circuits", return_value=circuits
            ),
            patch.object(benchmark_module, "Exp2Oracle", BenchmarkOracleStub),
        ):
            row = benchmark_module.benchmark_case(
                backend="numpy",
                num_qubits=1,
                m=20,
                repeats=1,
                warmups=0,
                global_seed=123,
                sigma=0.01,
                case_mode="many-circuits",
                distinct_circuits=3,
                collect_diagnostics=True,
                tensorcircuit_dtype="complex128",
            )

        self.assertEqual(row["case_mode"], "many-circuits")
        self.assertEqual(row["distinct_circuits"], 3)
        self.assertEqual(row["fallback_to_numpy_count"], 0)
        self.assertEqual(len(BenchmarkOracleStub.instances[-1].calls), 3)

    def test_benchmark_jax_case_reports_neutral_diagnostics(self):
        BenchmarkOracleStub.instances = []
        circuits = [
            ("bench_jax", [{"name": "U3", "act_on": [0], "parametric": True}])
        ]
        with (
            patch.object(
                benchmark_module, "build_benchmark_circuits", return_value=circuits
            ),
            patch.object(benchmark_module, "Exp2Oracle", BenchmarkOracleStub),
        ):
            row = benchmark_module.benchmark_case(
                backend="jax",
                num_qubits=1,
                m=20,
                repeats=1,
                warmups=0,
                global_seed=123,
                sigma=0.01,
                case_mode="same-circuit",
                distinct_circuits=1,
                collect_diagnostics=True,
                tensorcircuit_dtype="complex128",
            )

        self.assertEqual(row["backend"], "jax")
        self.assertTrue(row["probe_available"])
        self.assertEqual(row["last_backend_device"], "CudaDevice(id=0)")
        self.assertIn("runner_build_count", row)
        self.assertIn("runner_cache_hits", row)
        self.assertIn("backend_execute_seconds", row)
        self.assertGreater(row["runner_build_seconds"], 0.0)
        self.assertGreater(row["parameter_batch_seconds"], 0.0)
        self.assertGreater(row["backend_execute_seconds"], 0.0)

    def test_benchmark_parse_args_accepts_jax_backend(self):
        with patch("sys.argv", ["benchmark_exp2_backend.py", "--backends", "jax"]):
            args = benchmark_module.parse_args()
        self.assertEqual(args.backends, "jax")

    def test_benchmark_parse_args_default_backends_excludes_jax(self):
        with patch("sys.argv", ["benchmark_exp2_backend.py"]):
            args = benchmark_module.parse_args()
        self.assertEqual(args.backends, "numpy,tensorcircuit")

    @unittest.skipUnless(
        exp2_module.tc is not None
        and exp2_module.tf is not None
        and exp2_module.get_tensorflow_gpu_probe().available,
        "tensorcircuit GPU backend unavailable",
    )
    def test_exp2_tensorcircuit_matches_numpy_reference_on_q7(self):
        gate_list = [
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "CZ", "act_on": [5, 6], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [1, 2], "parametric": False},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [1], "parametric": True},
            {"name": "CZ", "act_on": [5, 6], "parametric": False},
            {"name": "U3", "act_on": [3], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "CZ", "act_on": [3, 4], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [6], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "CZ", "act_on": [3, 4], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [0], "parametric": True},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "CZ", "act_on": [4, 5], "parametric": False},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "U3", "act_on": [2], "parametric": True},
            {"name": "U3", "act_on": [4], "parametric": True},
            {"name": "U3", "act_on": [5], "parametric": True},
            {"name": "CZ", "act_on": [0, 1], "parametric": False},
            {"name": "CZ", "act_on": [2, 3], "parametric": False},
            {"name": "U3", "act_on": [6], "parametric": True},
        ]
        oracle_np = Exp2Oracle(base_seed=29, max_m=20, sigma=0.01, backend="numpy")
        oracle_tc = Exp2Oracle(
            base_seed=29, max_m=20, sigma=0.01, backend="tensorcircuit"
        )

        h_np = oracle_np.get_h_terms("q7_tc_ref", gate_list, 7, 20)
        h_tc = oracle_tc.get_h_terms("q7_tc_ref", gate_list, 7, 20)

        np.testing.assert_allclose(h_tc, h_np, rtol=1e-9, atol=1e-9)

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
            self.assertIn("retry_attempts_by_group", build_pairs_stage)
            self.assertIn("retry_accepted_by_group", build_pairs_stage)
            self.assertIn("retry_exhausted_by_group", build_pairs_stage)
            self.assertEqual(
                build_pairs_stage["exp2_runtime_diagnostics"]["backend_selected"],
                "numpy",
            )
            self.assertEqual(
                build_pairs_stage["exp2_runtime_diagnostics"]["last_backend_device"],
                "cpu",
            )
            self.assertIn(
                "probe_reason",
                build_pairs_stage["exp2_runtime_diagnostics"],
            )
            self.assertEqual(
                build_pairs_stage["exp2_backend_policy"],
                {
                    "mode": "hybrid",
                    "tensor_precision": "complex128",
                    "tensorcircuit_min_qubits": 7,
                    "tensorcircuit_min_m": 5000,
                },
            )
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
            self.assertIn("Retry attempts", re_audit_report)
            self.assertIn("Retry accepted", re_audit_report)
            self.assertIn("Retry exhausted", re_audit_report)
            self.assertIn("retry_attempts", audit_payload)
            self.assertIn("report_path", audit_payload)

            manifest = load_manifest(cfg.manifest_path)
            self.assertEqual(
                manifest["stages"]["gold-audit"]["exp2_backend_policy"],
                {
                    "mode": "hybrid",
                    "tensor_precision": "complex128",
                    "tensorcircuit_min_qubits": 7,
                    "tensorcircuit_min_m": 5000,
                },
            )
            self.assertEqual(
                manifest["stages"]["re-audit"]["exp2_backend_policy"],
                {
                    "mode": "hybrid",
                    "tensor_precision": "complex128",
                    "tensorcircuit_min_qubits": 7,
                    "tensorcircuit_min_m": 5000,
                },
            )
            self.assertEqual(
                manifest["stages"]["gold-audit"]["exp2_runtime_diagnostics"][
                    "backend_selected"
                ],
                "numpy",
            )
            self.assertEqual(
                manifest["stages"]["gold-audit"]["exp2_runtime_diagnostics"][
                    "last_backend_device"
                ],
                "cpu",
            )
            self.assertEqual(
                manifest["stages"]["re-audit"]["exp2_runtime_diagnostics"][
                    "backend_selected"
                ],
                "numpy",
            )
            self.assertEqual(
                manifest["stages"]["re-audit"]["exp2_runtime_diagnostics"][
                    "last_backend_device"
                ],
                "cpu",
            )

    def test_merge_v0_dataset_shards_produces_valid_merged_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            shard_q4 = V0Config(
                artifact_root=str(Path(td) / "q4"),
                qubits=[4],
                circuits_per_qubit=16,
                m_tiers=[20, 40],
                gold_m=60,
                bootstrap_iters=100,
                target_accepted_pairs_total=6,
                gold_subset_size=4,
                global_seed=101,
                window_tiers_by_qubits={},
                window_gate_fraction_cap_by_qubits={},
                uncertain_retry_m_tiers_by_qubits={},
            )
            shard_q5 = V0Config(
                artifact_root=str(Path(td) / "q5"),
                qubits=[5],
                circuits_per_qubit=16,
                m_tiers=[20, 40],
                gold_m=60,
                bootstrap_iters=100,
                target_accepted_pairs_total=6,
                gold_subset_size=4,
                global_seed=202,
                window_tiers_by_qubits={},
                window_gate_fraction_cap_by_qubits={},
                uncertain_retry_m_tiers_by_qubits={},
            )

            for cfg in (shard_q4, shard_q5):
                run_generate_circuits(cfg)
                run_estimate_exp2(cfg)
                run_split(cfg)
                run_build_pairs(cfg)
                run_gold_audit(cfg)

            merged_root = Path(td) / "merged"
            summary = merge_shards_module.merge_artifact_roots(
                artifact_roots=[shard_q4.artifact_dir, shard_q5.artifact_dir],
                output_root=merged_root,
            )

            circuits = read_parquet(merged_root / "circuits.parquet")
            ranking_pairs = read_parquet(merged_root / "ranking_pairs.parquet")
            equivalence_pairs = read_parquet(merged_root / "equivalence_pairs.parquet")
            gold_subset = read_parquet(merged_root / "gold_subset.parquet")
            validate_schema(circuits, ranking_pairs, equivalence_pairs)

            self.assertEqual(summary["circuits_total"], int(len(circuits)))
            self.assertEqual(summary["ranking_pairs_total"], int(len(ranking_pairs)))
            self.assertEqual(
                summary["equivalence_pairs_total"], int(len(equivalence_pairs))
            )
            self.assertEqual(summary["gold_subset_size"], int(len(gold_subset)))
            self.assertEqual(set(circuits["num_qubits"].astype(int).unique()), {4, 5})
            self.assertEqual(len(gold_subset), 8)

            manifest = load_manifest(merged_root / "manifest.json")
            self.assertEqual(
                sorted(stage for stage in manifest["stages"].keys()),
                ["merge-shards"],
            )
            self.assertEqual(len(manifest["merged_from"]), 2)


if __name__ == "__main__":
    unittest.main()
