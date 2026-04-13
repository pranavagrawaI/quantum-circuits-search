from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is importable when this script is executed directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v0_dataset.circuit import build_circuit_rows, circuit_signature, parse_gate_list
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle, get_jax_backend_probe, get_tensorflow_gpu_probe, tf


def _csv_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _csv_values(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Exp2 oracle backends with compile-aware timing"
    )
    parser.add_argument(
        "--backends",
        type=str,
        default="numpy,tensorcircuit",
        help="Comma-separated backends to benchmark",
    )
    parser.add_argument(
        "--qubits",
        type=str,
        default="4,6,7",
        help="Comma-separated qubit counts",
    )
    parser.add_argument(
        "--m-values",
        type=str,
        default="200,1000,5000",
        help="Comma-separated Exp2 sample counts",
    )
    parser.add_argument(
        "--case-mode",
        choices=["same-circuit", "many-circuits"],
        default="same-circuit",
        help="Whether to benchmark one reused circuit or many distinct signatures",
    )
    parser.add_argument(
        "--distinct-circuits",
        type=int,
        default=20,
        help="Number of distinct circuits for many-circuits mode",
    )
    parser.add_argument(
        "--tensor-dtypes",
        type=str,
        default="complex128",
        help="Comma-separated TensorCircuit dtypes to benchmark",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timed repeats per backend/q/m case",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=1,
        help="Number of untimed warmup runs per backend/q/m case",
    )
    parser.add_argument(
        "--global-seed",
        type=int,
        default=20260307,
        help="Seed used for deterministic circuit generation",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.01,
        help="Gaussian kernel sigma for Exp2",
    )
    parser.add_argument(
        "--collect-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collect Exp2Oracle diagnostics for benchmark output",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Optional path to write raw benchmark results as JSON",
    )
    return parser.parse_args()


def build_benchmark_circuits(
    num_qubits: int, global_seed: int, count: int
) -> list[tuple[str, list[dict[str, Any]]]]:
    cfg = V0Config(global_seed=global_seed)
    gate_count_min, gate_count_max = cfg.gate_count_range_for(int(num_qubits))
    out: list[tuple[str, list[dict[str, Any]]]] = []
    seen: set[tuple[tuple[Any, ...], ...]] = set()
    seed_offset = 0
    batch_size = max(int(count), 4)

    while len(out) < int(count):
        rows = build_circuit_rows(
            num_qubits=int(num_qubits),
            circuits_per_qubit=int(batch_size),
            gate_count_min=gate_count_min,
            gate_count_max=gate_count_max,
            seed=int(global_seed + (num_qubits * 10000) + seed_offset),
        )
        seed_offset += 1000
        for row in rows:
            gate_list = parse_gate_list(str(row["gate_list_json"]))
            signature = circuit_signature(gate_list)
            if signature in seen:
                continue
            seen.add(signature)
            out.append((str(row["circuit_id"]), gate_list))
            if len(out) >= int(count):
                break
    return out


def _run_case_once(
    oracle: Exp2Oracle,
    circuits: list[tuple[str, list[dict[str, Any]]]],
    num_qubits: int,
    m: int,
    tag_prefix: str,
) -> tuple[float, float, int]:
    start = time.perf_counter()
    estimates: list[float] = []
    term_count = 0
    for offset, (circuit_id, gate_list) in enumerate(circuits):
        tag = f"{tag_prefix}::{offset}::{circuit_id}"
        terms = oracle.get_h_terms(tag, gate_list, int(num_qubits), int(m))
        estimates.append(float(terms.mean()) if len(terms) else 0.0)
        term_count = int(len(terms))
        oracle._cache.pop((tag, int(num_qubits)), None)
    elapsed = time.perf_counter() - start
    mean_estimate = float(statistics.mean(estimates)) if estimates else 0.0
    return elapsed, mean_estimate, term_count


def _numeric_diagnostics_delta(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in after.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        out[key] = float(value) - float(before.get(key, 0.0))
    return out


def benchmark_case(
    backend: str,
    num_qubits: int,
    m: int,
    repeats: int,
    warmups: int,
    global_seed: int,
    sigma: float,
    case_mode: str,
    distinct_circuits: int,
    collect_diagnostics: bool,
    tensorcircuit_dtype: str,
) -> dict[str, Any]:
    circuit_count = 1 if case_mode == "same-circuit" else int(distinct_circuits)
    circuits = build_benchmark_circuits(int(num_qubits), int(global_seed), circuit_count)
    oracle = Exp2Oracle(
        base_seed=int(global_seed + 202),
        max_m=int(m),
        sigma=float(sigma),
        backend=backend,
        collect_diagnostics=bool(collect_diagnostics),
        tensorcircuit_dtype=str(tensorcircuit_dtype),
    )

    for idx in range(int(warmups)):
        _run_case_once(
            oracle=oracle,
            circuits=circuits,
            num_qubits=int(num_qubits),
            m=int(m),
            tag_prefix=f"warmup::{backend}::{num_qubits}::{m}::{idx}",
        )

    elapsed_seconds: list[float] = []
    estimate_values: list[float] = []
    term_counts: list[int] = []
    timed_diag_deltas: list[dict[str, float]] = []
    for idx in range(int(repeats)):
        diag_before = oracle.diagnostics_snapshot()
        elapsed, estimate, term_count = _run_case_once(
            oracle=oracle,
            circuits=circuits,
            num_qubits=int(num_qubits),
            m=int(m),
            tag_prefix=f"timed::{backend}::{num_qubits}::{m}::{idx}",
        )
        diag_after = oracle.diagnostics_snapshot()
        timed_diag_deltas.append(_numeric_diagnostics_delta(diag_before, diag_after))
        elapsed_seconds.append(float(elapsed))
        estimate_values.append(float(estimate))
        term_counts.append(int(term_count))

    diagnostics = oracle.diagnostics_snapshot()
    mean_parameter_seconds = (
        float(
            statistics.mean(
                delta.get("parameter_batch_seconds", 0.0)
                for delta in timed_diag_deltas
            )
        )
        if timed_diag_deltas
        else 0.0
    )
    mean_backend_execute_seconds = (
        float(
            statistics.mean(
                delta.get("backend_execute_seconds", 0.0)
                for delta in timed_diag_deltas
            )
        )
        if timed_diag_deltas
        else 0.0
    )
    out = {
        "backend": str(backend),
        "oracle_backend": str(oracle.backend_name),
        "case_mode": str(case_mode),
        "num_qubits": int(num_qubits),
        "m": int(m),
        "warmups": int(warmups),
        "repeats": int(repeats),
        "distinct_circuits": int(circuit_count),
        "tensorcircuit_dtype": str(tensorcircuit_dtype),
        "timings_seconds": elapsed_seconds,
        "mean_seconds": float(statistics.mean(elapsed_seconds)),
        "median_seconds": float(statistics.median(elapsed_seconds)),
        "min_seconds": float(min(elapsed_seconds)),
        "max_seconds": float(max(elapsed_seconds)),
        "mean_estimate": float(statistics.mean(estimate_values)),
        "term_count": int(term_counts[0]) if term_counts else 0,
        "circuit_id": str(circuits[0][0]),
        "gate_count": int(len(circuits[0][1])),
        "probe_available": bool(diagnostics["probe_available"]),
        "probe_reason": str(diagnostics["probe_reason"]),
        "runner_build_count": int(diagnostics["runner_build_count"]),
        "runner_cache_hits": int(diagnostics["runner_cache_hits"]),
        "runner_build_seconds": float(diagnostics["runner_build_seconds"]),
        "parameter_batch_seconds": mean_parameter_seconds,
        "backend_execute_seconds": mean_backend_execute_seconds,
        "fallback_to_numpy_count": int(diagnostics["fallback_to_numpy_count"]),
        "last_backend_device": str(diagnostics["last_backend_device"]),
        "tensor_probe_available": bool(diagnostics["tensor_probe_available"]),
        "tensor_probe_reason": str(diagnostics["tensor_probe_reason"]),
        "tensor_runner_build_count": int(diagnostics["tensor_runner_build_count"]),
        "tensor_runner_build_seconds": float(
            diagnostics["tensor_runner_build_seconds"]
        ),
        "last_tensor_device": str(diagnostics["last_tensor_device"]),
        "jax_probe_available": bool(diagnostics["jax_probe_available"]),
        "jax_probe_reason": str(diagnostics["jax_probe_reason"]),
        "jax_runner_build_count": int(diagnostics["jax_runner_build_count"]),
        "jax_runner_build_seconds": float(diagnostics["jax_runner_build_seconds"]),
        "last_jax_device": str(diagnostics["last_jax_device"]),
        "visible_gpus": list(diagnostics["visible_gpus"]),
        "selected_device": str(diagnostics["selected_device"]),
        "jax_visible_devices": list(diagnostics["jax_visible_devices"]),
        "jax_selected_device": str(diagnostics["jax_selected_device"]),
    }
    if len(elapsed_seconds) > 1:
        out["stdev_seconds"] = float(statistics.stdev(elapsed_seconds))
    else:
        out["stdev_seconds"] = 0.0
    return out


def _gpu_summary() -> list[str]:
    summary: list[str] = []
    if tf is not None:
        try:
            summary.extend(
                [f"tensorflow:{gpu}" for gpu in get_tensorflow_gpu_probe().visible_gpus]
            )
        except Exception:
            pass
    try:
        jax_probe = get_jax_backend_probe()
        summary.extend(
            [f"jax:{device}" for device in jax_probe.visible_devices]
            if jax_probe.available
            else []
        )
    except Exception:
        pass
    return summary


def _print_summary(results: list[dict[str, Any]]) -> None:
    print()
    print("Exp2 backend benchmark")
    print(f"Visible GPUs: {_gpu_summary()}")
    print()
    print(
        "backend | dtype | mode | q | m | circuits | mean_s | build_s | param_s | exec_s | probe | device | estimate"
    )
    print("-" * 160)
    for row in results:
        print(
            f"{row['backend']:12s} | "
            f"{row['tensorcircuit_dtype']:10s} | "
            f"{row['case_mode']:13s} | "
            f"{row['num_qubits']:>1d} | "
            f"{row['m']:>5d} | "
            f"{row['distinct_circuits']:>8d} | "
            f"{row['mean_seconds']:>6.3f} | "
            f"{row['runner_build_seconds']:>7.3f} | "
            f"{row['parameter_batch_seconds']:>7.3f} | "
            f"{row['backend_execute_seconds']:>6.3f} | "
            f"{str(row['probe_available']):>5s} | "
            f"{row['last_backend_device'][:26]:26s} | "
            f"{row['mean_estimate']:.8f}"
        )


def main() -> int:
    args = parse_args()
    backends = _csv_values(args.backends)
    qubits = _csv_ints(args.qubits)
    m_values = _csv_ints(args.m_values)
    tensor_dtypes = _csv_values(args.tensor_dtypes)

    results = []
    for backend in backends:
        dtype_values = tensor_dtypes if backend != "numpy" else [tensor_dtypes[0]]
        for tensorcircuit_dtype in dtype_values:
            for num_qubits in qubits:
                for m in m_values:
                    print(
                        f"[benchmark] backend={backend} dtype={tensorcircuit_dtype} "
                        f"mode={args.case_mode} q={num_qubits} m={m} "
                        f"warmups={args.warmups} repeats={args.repeats}",
                        flush=True,
                    )
                    results.append(
                        benchmark_case(
                            backend=backend,
                            num_qubits=int(num_qubits),
                            m=int(m),
                            repeats=int(args.repeats),
                            warmups=int(args.warmups),
                            global_seed=int(args.global_seed),
                            sigma=float(args.sigma),
                            case_mode=str(args.case_mode),
                            distinct_circuits=int(args.distinct_circuits),
                            collect_diagnostics=bool(args.collect_diagnostics),
                            tensorcircuit_dtype=str(tensorcircuit_dtype),
                        )
                    )

    _print_summary(results)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print()
        print(f"Wrote JSON results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
