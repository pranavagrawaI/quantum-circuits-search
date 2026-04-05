from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class V0Config:
    artifact_root: str = "artifacts/v0_exp2_ranking"
    qubits: list[int] = field(default_factory=lambda: [4, 5, 6])
    include_qubit_8: bool = False
    circuits_per_qubit: int = 500
    gate_count_min: int = 8
    gate_count_max: int = 40
    global_seed: int = 20260307

    m_tiers: list[int] = field(default_factory=lambda: [200, 500, 1000])
    gold_m: int = 5000
    confidence: float = 0.95
    margin_floor: float = 0.005
    bootstrap_iters: int = 1000
    gaussian_kernel_sigma: float = 0.01

    target_accepted_pairs_total: int = 8000
    max_pair_attempt_factor: int = 5
    window_tiers: list[tuple[int, int]] = field(
        default_factory=lambda: [(2, 2), (3, 2), (3, 3)]
    )
    window_gate_fraction_cap: float = 0.20
    window_cz_fraction_cap: float = 0.25
    screen_probe_count: int = 3
    screen_equiv_epsilon: float = 1e-8

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    gold_subset_size: int = 100
    compute_exp1_gold: bool = False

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

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_json(path: str | Path) -> "V0Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return V0Config(**raw)

    def to_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
