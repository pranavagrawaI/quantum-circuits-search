from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def _u3_matrix(theta: float, phi: float, lam: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=np.complex128,
    )


def _apply_single_qubit(
    state: np.ndarray, mat: np.ndarray, qubit: int, num_qubits: int
) -> np.ndarray:
    tensor = state.reshape([2] * num_qubits)
    tensor = np.moveaxis(tensor, qubit, 0).reshape(2, -1)
    tensor = mat @ tensor
    tensor = tensor.reshape([2] + [2] * (num_qubits - 1))
    tensor = np.moveaxis(tensor, 0, qubit)
    return tensor.reshape(-1)


def _apply_cz(state: np.ndarray, q1: int, q2: int, num_qubits: int) -> np.ndarray:
    idx = np.arange(2**num_qubits)
    mask = ((idx >> q1) & 1) & ((idx >> q2) & 1)
    new_state = state.copy()
    new_state[mask == 1] *= -1.0
    return new_state


def _sample_probabilities_for_seed(
    gate_list: list[dict[str, Any]], num_qubits: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state = np.zeros(2**num_qubits, dtype=np.complex128)
    state[0] = 1.0 + 0.0j

    for gate in gate_list:
        if gate["name"] == "U3":
            theta, phi, lam = rng.uniform(-2.0 * np.pi, 2.0 * np.pi, size=3)
            mat = _u3_matrix(float(theta), float(phi), float(lam))
            state = _apply_single_qubit(state, mat, int(gate["act_on"][0]), num_qubits)
        elif gate["name"] == "CZ":
            state = _apply_cz(
                state, int(gate["act_on"][0]), int(gate["act_on"][1]), num_qubits
            )
        else:
            raise ValueError(f"Unsupported gate type in Exp2 estimator: {gate['name']}")

    probs = (state * np.conjugate(state)).real.astype(np.float64)
    probs /= probs.sum()
    return probs


def _sample_uniform_simplex(num_qubits: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = (2**num_qubits) - 1
    cuts = np.sort(rng.uniform(0.0, 1.0, size=points))
    s = np.concatenate([[0.0], cuts, [1.0]])
    return np.diff(s).astype(np.float64)


def _rbf_kernel(x: np.ndarray, y: np.ndarray, sigma: float) -> float:
    diff = x - y
    return float(np.exp(-(diff @ diff) / (4.0 * sigma)))


def _linear_time_mmd_terms(
    x_samples: np.ndarray, y_samples: np.ndarray, sigma: float
) -> np.ndarray:
    if x_samples.shape[0] != y_samples.shape[0]:
        raise ValueError("x_samples and y_samples must have the same length")
    if x_samples.shape[0] % 2 == 1:
        raise ValueError("Number of samples must be even for linear-time MMD estimator")

    terms = []
    for i in range(0, x_samples.shape[0], 2):
        x1 = x_samples[i]
        x2 = x_samples[i + 1]
        y1 = y_samples[i]
        y2 = y_samples[i + 1]
        term = (
            _rbf_kernel(x1, x2, sigma)
            + _rbf_kernel(y1, y2, sigma)
            - _rbf_kernel(x1, y2, sigma)
            - _rbf_kernel(x2, y1, sigma)
        )
        terms.append(term)
    return np.array(terms, dtype=np.float64)


@dataclass
class Exp2Estimate:
    estimate: float
    stderr: float
    sample_count: int
    seed: int


class Exp2Oracle:
    """Deterministic Exp2 oracle with per-circuit caching for tier escalation."""

    def __init__(self, base_seed: int, max_m: int, sigma: float) -> None:
        if max_m < 2:
            raise ValueError("max_m must be >= 2")
        if max_m % 2 == 1:
            max_m -= 1
        self.base_seed = int(base_seed)
        self.max_m = int(max_m)
        self.sigma = float(sigma)

        self._sample_seed_schedule: dict[int, np.ndarray] = {}
        self._uniform_samples: dict[int, np.ndarray] = {}
        self._cache: dict[tuple[str, int], dict[str, Any]] = {}

    def seed_schedule(self, num_qubits: int, m: int) -> list[int]:
        m_eff = self._normalize_m(m)
        self._ensure_qubit_init(num_qubits)
        return self._sample_seed_schedule[num_qubits][:m_eff].astype(np.int64).tolist()

    def estimate_exp2(
        self,
        circuit_id: str,
        gate_list: list[dict[str, Any]],
        num_qubits: int,
        m: int,
    ) -> Exp2Estimate:
        terms = self.get_h_terms(circuit_id, gate_list, num_qubits, m)
        if len(terms) == 0:
            return Exp2Estimate(
                estimate=0.0, stderr=0.0, sample_count=0, seed=self.base_seed
            )
        stderr = (
            float(np.std(terms, ddof=1) / np.sqrt(len(terms)))
            if len(terms) > 1
            else 0.0
        )
        return Exp2Estimate(
            estimate=float(np.mean(terms)),
            stderr=stderr,
            sample_count=int(2 * len(terms)),
            seed=self.base_seed,
        )

    def get_h_terms(
        self,
        circuit_id: str,
        gate_list: list[dict[str, Any]],
        num_qubits: int,
        m: int,
    ) -> np.ndarray:
        m_eff = self._normalize_m(m)
        self._ensure_qubit_init(num_qubits)
        key = (circuit_id, num_qubits)

        if key not in self._cache:
            self._cache[key] = {
                "x_samples": [],
                "h_terms": [],
                "computed_samples": 0,
            }
        entry = self._cache[key]

        while entry["computed_samples"] < m_eff:
            idx = entry["computed_samples"]
            seed = int(self._sample_seed_schedule[num_qubits][idx])
            probs = _sample_probabilities_for_seed(gate_list, num_qubits, seed)
            entry["x_samples"].append(probs)
            entry["computed_samples"] += 1

        needed_blocks = m_eff // 2
        while len(entry["h_terms"]) < needed_blocks:
            block_idx = len(entry["h_terms"])
            i = 2 * block_idx
            x1 = entry["x_samples"][i]
            x2 = entry["x_samples"][i + 1]
            y1 = self._uniform_samples[num_qubits][i]
            y2 = self._uniform_samples[num_qubits][i + 1]
            term = (
                _rbf_kernel(x1, x2, self.sigma)
                + _rbf_kernel(y1, y2, self.sigma)
                - _rbf_kernel(x1, y2, self.sigma)
                - _rbf_kernel(x2, y1, self.sigma)
            )
            entry["h_terms"].append(float(term))

        return np.array(entry["h_terms"][:needed_blocks], dtype=np.float64)

    def _ensure_qubit_init(self, num_qubits: int) -> None:
        if num_qubits in self._sample_seed_schedule:
            return

        ss_rng = np.random.default_rng(self.base_seed + (num_qubits * 1009))
        seeds = ss_rng.integers(
            1, np.iinfo(np.int32).max, size=self.max_m, dtype=np.int64
        )
        self._sample_seed_schedule[num_qubits] = seeds

        uniform = []
        for idx, seed in enumerate(seeds):
            uniform_seed = int(seed + 7919 + idx)
            uniform.append(_sample_uniform_simplex(num_qubits, uniform_seed))
        self._uniform_samples[num_qubits] = np.stack(uniform, axis=0)

    def _normalize_m(self, m: int) -> int:
        m_eff = min(int(m), self.max_m)
        if m_eff < 2:
            raise ValueError("m must be >= 2")
        if m_eff % 2 == 1:
            m_eff -= 1
        return m_eff


def estimate_exp2(
    circuit: list[dict[str, Any]],
    num_qubits: int,
    m: int,
    seed: int,
    sigma: float = 0.01,
) -> dict[str, float | int]:
    """Public API for one-off Exp2 estimation."""

    oracle = Exp2Oracle(base_seed=seed, max_m=m, sigma=sigma)
    out = oracle.estimate_exp2("single", circuit, num_qubits, m)
    return {
        "estimate": out.estimate,
        "stderr": out.stderr,
        "sample_count": out.sample_count,
        "seed": out.seed,
    }


def estimate_exp1_proxy(
    circuit: list[dict[str, Any]],
    num_qubits: int,
    m: int,
    seed: int,
    sigma: float = 0.01,
) -> dict[str, float | int]:
    """Optional Exp1 proxy for gold-subset sanity checks.

    In this v0 pipeline we expose the same MMD-style estimator as an Exp1 proxy
    to avoid introducing a second expensive oracle.
    """

    return estimate_exp2(
        circuit=circuit, num_qubits=num_qubits, m=m, seed=seed, sigma=sigma
    )
