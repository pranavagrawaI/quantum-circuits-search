from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _json_stable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_stable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_stable(item) for item in value]
    return value


DEFAULT_GATE_COUNT_MIN = 8
DEFAULT_GATE_COUNT_MAX = 40
EXP2_BACKEND_MODES = {"numpy", "tensorcircuit", "hybrid", "jax"}
EXP2_TENSOR_PRECISIONS = {"complex128", "complex64"}


@dataclass
class V0Config:
    artifact_root: str = "artifacts/v0_exp2_ranking"
    qubits: list[int] = field(default_factory=lambda: [4, 5, 6])
    include_qubit_8: bool = False
    circuits_per_qubit: int = 500
    gate_count_min: int = DEFAULT_GATE_COUNT_MIN
    gate_count_max: int = DEFAULT_GATE_COUNT_MAX
    global_seed: int = 20260307

    m_tiers: list[int] = field(default_factory=lambda: [200, 500, 1000])
    gold_m: int = 5000
    confidence: float = 0.95
    margin_floor: float = 0.005
    bootstrap_iters: int = 1000
    gaussian_kernel_sigma: float = 0.01
    exp2_estimate_backend: str = "numpy"
    exp2_pair_backend: str = "hybrid"
    exp2_gold_backend: str = "hybrid"
    exp2_reaudit_backend: str = "hybrid"
    exp2_hybrid_min_qubits: int = 7
    exp2_hybrid_min_m: int = 5000
    exp2_tensor_precision: str = "complex128"

    target_accepted_pairs_total: int = 8000
    max_pair_attempt_factor: int = 5
    window_tiers: list[tuple[int, int]] = field(
        default_factory=lambda: [(2, 2), (3, 2), (3, 3)]
    )
    window_gate_fraction_cap: float = 0.20
    window_tiers_by_qubits: dict[int, list[tuple[int, int]]] = field(
        default_factory=lambda: {
            4: [(2, 2), (2, 3), (3, 2), (3, 3)],
            5: [(2, 2), (2, 3), (3, 2), (3, 3)],
        }
    )
    window_gate_fraction_cap_by_qubits: dict[int, float] = field(
        default_factory=lambda: {4: 0.35, 5: 0.25}
    )
    uncertain_retry_m_tiers_by_qubits: dict[int, list[int]] = field(
        default_factory=lambda: {4: [2000, 5000], 5: [2000, 5000]}
    )
    window_cz_fraction_cap: float = 0.25
    screen_probe_count: int = 3
    screen_equiv_epsilon: float = 1e-8

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    gold_subset_size: int = 100
    compute_exp1_gold: bool = False

    def __post_init__(self) -> None:
        self.window_tiers = self._normalize_tier_list(self.window_tiers)
        self.window_tiers_by_qubits = {
            int(num_qubits): self._normalize_tier_list(tiers)
            for num_qubits, tiers in dict(self.window_tiers_by_qubits).items()
        }
        self.window_gate_fraction_cap_by_qubits = {
            int(num_qubits): float(cap)
            for num_qubits, cap in dict(self.window_gate_fraction_cap_by_qubits).items()
        }
        self.uncertain_retry_m_tiers_by_qubits = {
            int(num_qubits): self._normalize_m_tier_list(m_tiers)
            for num_qubits, m_tiers in dict(self.uncertain_retry_m_tiers_by_qubits).items()
        }
        self.exp2_estimate_backend = self._normalize_exp2_backend_mode(
            self.exp2_estimate_backend
        )
        self.exp2_pair_backend = self._normalize_exp2_backend_mode(
            self.exp2_pair_backend
        )
        self.exp2_gold_backend = self._normalize_exp2_backend_mode(
            self.exp2_gold_backend
        )
        self.exp2_reaudit_backend = self._normalize_exp2_backend_mode(
            self.exp2_reaudit_backend
        )
        self.exp2_tensor_precision = self._normalize_exp2_tensor_precision(
            self.exp2_tensor_precision
        )
        self.exp2_hybrid_min_qubits = int(self.exp2_hybrid_min_qubits)
        self.exp2_hybrid_min_m = int(self.exp2_hybrid_min_m)
        if self.exp2_hybrid_min_qubits < 1:
            raise ValueError("exp2_hybrid_min_qubits must be >= 1")
        if self.exp2_hybrid_min_m < 2:
            raise ValueError("exp2_hybrid_min_m must be >= 2")

    @property
    def active_qubits(self) -> list[int]:
        qubits = list(self.qubits)
        if self.include_qubit_8 and 8 not in qubits:
            qubits.append(8)
        return sorted(set(qubits))

    @property
    def artifact_dir(self) -> Path:
        return Path(self.artifact_root)

    @property
    def circuits_path(self) -> Path:
        return self.artifact_dir / "circuits.parquet"

    @property
    def ranking_pairs_path(self) -> Path:
        return self.artifact_dir / "ranking_pairs.parquet"

    @property
    def equivalence_pairs_path(self) -> Path:
        return self.artifact_dir / "equivalence_pairs.parquet"

    @property
    def pairs_path(self) -> Path:
        return self.ranking_pairs_path

    @property
    def gold_path(self) -> Path:
        return self.artifact_dir / "gold_subset.parquet"

    @property
    def audit_report_path(self) -> Path:
        return self.artifact_dir / "audit_report.md"

    @property
    def re_audit_report_path(self) -> Path:
        return self.artifact_dir / "re_audit_report.md"

    @property
    def manifest_path(self) -> Path:
        return self.artifact_dir / "manifest.json"

    @property
    def baseline_metrics_path(self) -> Path:
        return self.artifact_dir / "baseline_metrics.json"

    @property
    def max_compare_m(self) -> int:
        retry_tiers = [
            int(m)
            for tiers in self.uncertain_retry_m_tiers_by_qubits.values()
            for m in tiers
        ]
        return max([int(m) for m in self.m_tiers] + retry_tiers)

    def stage_seed(self, stage: str) -> int:
        offsets = {
            "generate": 101,
            "estimate": 202,
            "split": 303,
            "pairs": 404,
            "gold": 505,
            "baseline": 606,
            "sampling": 707,
        }
        return int(self.global_seed + offsets.get(stage, 999))

    def window_tiers_for(self, num_qubits: int) -> list[tuple[int, int]]:
        return list(
            self.window_tiers_by_qubits.get(int(num_qubits), self.window_tiers)
        )

    def gate_count_range_for(self, num_qubits: int) -> tuple[int, int]:
        if (
            int(self.gate_count_min) != DEFAULT_GATE_COUNT_MIN
            or int(self.gate_count_max) != DEFAULT_GATE_COUNT_MAX
        ):
            return int(self.gate_count_min), int(self.gate_count_max)
        if int(num_qubits) >= 4:
            gate_min = int((int(num_qubits) - 2) * 5)
            return gate_min, gate_min + 19
        return int(self.gate_count_min), int(self.gate_count_max)

    def window_gate_fraction_cap_for(self, num_qubits: int) -> float:
        return float(
            self.window_gate_fraction_cap_by_qubits.get(
                int(num_qubits), self.window_gate_fraction_cap
            )
        )

    def uncertain_retry_m_tiers_for(self, num_qubits: int) -> list[int]:
        return list(self.uncertain_retry_m_tiers_by_qubits.get(int(num_qubits), []))

    def exp2_backend_mode_for(self, stage: str) -> str:
        mapping = {
            "estimate": self.exp2_estimate_backend,
            "pairs": self.exp2_pair_backend,
            "gold": self.exp2_gold_backend,
            "reaudit": self.exp2_reaudit_backend,
        }
        try:
            return str(mapping[str(stage)])
        except KeyError as exc:
            raise ValueError(f"Unsupported Exp2 stage: {stage}") from exc

    def exp2_backend_for(self, stage: str, num_qubits: int, m: int) -> str:
        mode = self.exp2_backend_mode_for(stage)
        if mode != "hybrid":
            return mode
        if (
            int(num_qubits) >= int(self.exp2_hybrid_min_qubits)
            and int(m) >= int(self.exp2_hybrid_min_m)
        ):
            return "tensorcircuit"
        return "numpy"

    def exp2_backend_policy_for(self, stage: str) -> dict[str, int | str]:
        mode = self.exp2_backend_mode_for(stage)
        policy: dict[str, int | str] = {
            "mode": mode,
            "tensor_precision": self.exp2_tensor_precision,
        }
        if mode == "hybrid":
            policy["tensorcircuit_min_qubits"] = int(self.exp2_hybrid_min_qubits)
            policy["tensorcircuit_min_m"] = int(self.exp2_hybrid_min_m)
        return policy

    def to_dict(self) -> dict[str, Any]:
        return _json_stable(dataclasses.asdict(self))

    @staticmethod
    def from_json(path: str | Path) -> "V0Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return V0Config(**raw)

    def to_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)

    @staticmethod
    def _normalize_tier_list(tiers: list[tuple[int, int]] | list[list[int]]) -> list[tuple[int, int]]:
        return [(int(qubits), int(layers)) for qubits, layers in list(tiers)]

    @staticmethod
    def _normalize_m_tier_list(m_tiers: list[int]) -> list[int]:
        return sorted({int(m) for m in list(m_tiers)})

    @staticmethod
    def _normalize_exp2_backend_mode(mode: str) -> str:
        normalized = str(mode).strip().lower()
        if normalized not in EXP2_BACKEND_MODES:
            raise ValueError(f"Unsupported Exp2 backend mode: {mode}")
        return normalized

    @staticmethod
    def _normalize_exp2_tensor_precision(precision: str) -> str:
        normalized = str(precision).strip().lower()
        if normalized not in EXP2_TENSOR_PRECISIONS:
            raise ValueError(f"Unsupported Exp2 tensor precision: {precision}")
        return normalized
