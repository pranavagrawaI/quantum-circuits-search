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

from v0_dataset.circuit import build_circuit_rows, parse_gate_list
from v0_dataset.config import V0Config
from v0_dataset.exp2 import Exp2Oracle, tf


def _csv_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Exp2 oracle backends with warmup-aware timing"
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
        "--output-json",
        type=str,
        default="",
        help="Optional path to write raw benchmark results as JSON",
    )
    return parser.parse_args()


def build_benchmark_circuit(num_qubits: int, global_seed: int) -> tuple[str, list[dict[str, Any]]]:
    cfg = V0Config(global_seed=global_seed)
    gate_count_min, gate_count_max = cfg.gate_count_range_for(int(num_qubits))
    rows = build_circuit_rows(
        num_qubits=int(num_qubits),
        circuits_per_qubit=1,
        gate_count_min=gate_count_min,
        gate_count_max=gate_count_max,
        seed=int(global_seed + (num_qubits * 10000)),
    )
    row = rows[0]
    return str(row["circuit_id"]), parse_gate_list(str(row["gate_list_json"]))


def benchmark_case(
    backend: str,
    num_qubits: int,
    m: int,
    repeats: int,
    warmups: int,
    global_seed: int,
    sigma: float,
) -> dict[str, Any]:
    circuit_id, gate_list = build_benchmark_circuit(num_qubits, global_seed)
    oracle = Exp2Oracle(
        base_seed=int(global_seed + 202),
        max_m=int(m),
        sigma=float(sigma),
        backend=backend,
    )

    def run_once(tag: str) -> float:
        key = (tag, int(num_qubits))
        start = time.perf_counter()
        terms = oracle.get_h_terms(tag, gate_list, int(num_qubits), int(m))
        elapsed = time.perf_counter() - start
        oracle._cache.pop(key, None)
        return elapsed, float(terms.mean()), int(len(terms))

    for idx in range(int(warmups)):
        run_once(f"warmup::{circuit_id}::{backend}::{num_qubits}::{m}::{idx}")

    elapsed_seconds: list[float] = []
    estimate_values: list[float] = []
    term_counts: list[int] = []
    for idx in range(int(repeats)):
        elapsed, estimate, term_count = run_once(
            f"timed::{circuit_id}::{backend}::{num_qubits}::{m}::{idx}"
        )
        elapsed_seconds.append(float(elapsed))
        estimate_values.append(float(estimate))
        term_counts.append(int(term_count))

    out = {
        "backend": str(backend),
        "oracle_backend": str(oracle.backend_name),
        "num_qubits": int(num_qubits),
        "m": int(m),
        "warmups": int(warmups),
        "repeats": int(repeats),
        "timings_seconds": elapsed_seconds,
        "mean_seconds": float(statistics.mean(elapsed_seconds)),
        "median_seconds": float(statistics.median(elapsed_seconds)),
        "min_seconds": float(min(elapsed_seconds)),
        "max_seconds": float(max(elapsed_seconds)),
        "mean_estimate": float(statistics.mean(estimate_values)),
        "term_count": int(term_counts[0]) if term_counts else 0,
        "circuit_id": str(circuit_id),
        "gate_count": int(len(gate_list)),
    }
    if len(elapsed_seconds) > 1:
        out["stdev_seconds"] = float(statistics.stdev(elapsed_seconds))
    else:
        out["stdev_seconds"] = 0.0
    return out


def _gpu_summary() -> list[str]:
    if tf is None:
        return []
    try:
        devices = tf.config.list_physical_devices("GPU")
    except Exception:
        return []
    return [str(device) for device in devices]


def _print_summary(results: list[dict[str, Any]]) -> None:
    print()
    print("Exp2 backend benchmark")
    print(f"Visible GPUs: {_gpu_summary()}")
    print()
    print(
        "backend | q | m | gate_count | mean_s | median_s | min_s | max_s | stdev_s | estimate"
    )
    print("-" * 100)
    for row in results:
        print(
            f"{row['backend']:12s} | "
            f"{row['num_qubits']:>1d} | "
            f"{row['m']:>5d} | "
            f"{row['gate_count']:>10d} | "
            f"{row['mean_seconds']:>6.3f} | "
            f"{row['median_seconds']:>8.3f} | "
            f"{row['min_seconds']:>5.3f} | "
            f"{row['max_seconds']:>5.3f} | "
            f"{row['stdev_seconds']:>7.3f} | "
            f"{row['mean_estimate']:.8f}"
        )


def main() -> int:
    args = parse_args()
    backends = [part.strip() for part in args.backends.split(",") if part.strip()]
    qubits = _csv_ints(args.qubits)
    m_values = _csv_ints(args.m_values)

    results = []
    for backend in backends:
        for num_qubits in qubits:
            for m in m_values:
                print(
                    f"[benchmark] backend={backend} q={num_qubits} m={m} "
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
