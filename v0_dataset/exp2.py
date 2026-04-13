from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

tc = None
tf = None
_TENSOR_RUNTIME_IMPORT_ATTEMPTED = False

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
except Exception:
    jax = None
    jnp = None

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
    return state * _cz_phase_mask(num_qubits, q1, q2, dtype=state.dtype)


def _cz_phase_mask(
    num_qubits: int, q1: int, q2: int, dtype: np.dtype | type[np.complexfloating]
) -> np.ndarray:
    idx = np.arange(2**num_qubits, dtype=np.int64)
    bit1 = num_qubits - 1 - int(q1)
    bit2 = num_qubits - 1 - int(q2)
    mask = ((idx >> bit1) & 1) & ((idx >> bit2) & 1)
    phase = np.ones(2**num_qubits, dtype=dtype)
    phase[mask == 1] = -1.0
    return phase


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


def _sample_probabilities_for_seeds_numpy(
    gate_list: list[dict[str, Any]], num_qubits: int, seeds: np.ndarray
) -> np.ndarray:
    if len(seeds) == 0:
        return np.empty((0, 2**num_qubits), dtype=np.float64)
    return np.stack(
        [
            _sample_probabilities_for_seed(gate_list, num_qubits, int(seed))
            for seed in seeds
        ],
        axis=0,
    )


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

    x1 = x_samples[0::2]
    x2 = x_samples[1::2]
    y1 = y_samples[0::2]
    y2 = y_samples[1::2]

    def _rbf_kernel_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = a - b
        sq_norm = np.sum(diff * diff, axis=1)
        return np.exp(-sq_norm / (4.0 * sigma))

    return (
        _rbf_kernel_rows(x1, x2)
        + _rbf_kernel_rows(y1, y2)
        - _rbf_kernel_rows(x1, y2)
        - _rbf_kernel_rows(x2, y1)
    ).astype(np.float64, copy=False)


def _circuit_signature(
    gate_list: list[dict[str, Any]],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return tuple(
        (str(gate["name"]), tuple(int(q) for q in gate["act_on"])) for gate in gate_list
    )


def _next_power_of_two(value: int) -> int:
    return 1 << max(0, int(value) - 1).bit_length()


@dataclass
class Exp2Estimate:
    estimate: float
    stderr: float
    sample_count: int
    seed: int


@dataclass(frozen=True)
class TensorFlowGpuProbe:
    available: bool
    reason: str
    visible_gpus: tuple[str, ...]
    selected_device: str


@dataclass(frozen=True)
class JaxBackendProbe:
    available: bool
    reason: str
    visible_devices: tuple[str, ...]
    selected_device: str
    default_platform: str


_TENSORFLOW_GPU_PROBE_CACHE: TensorFlowGpuProbe | None = None
_JAX_BACKEND_PROBE_CACHE: JaxBackendProbe | None = None


def _load_tensor_runtime() -> tuple[Any, Any]:
    global tc, tf, _TENSOR_RUNTIME_IMPORT_ATTEMPTED
    if tc is not None and tf is not None:
        return tc, tf
    if not _TENSOR_RUNTIME_IMPORT_ATTEMPTED:
        _TENSOR_RUNTIME_IMPORT_ATTEMPTED = True
        try:
            import tensorcircuit as _tc
            import tensorflow as _tf
        except Exception:
            tc = None
            tf = None
        else:
            tc = _tc
            tf = _tf
    return tc, tf


def _probe_tensorflow_gpu() -> TensorFlowGpuProbe:
    tensorcircuit_runtime, tensorflow_runtime = _load_tensor_runtime()
    if tensorcircuit_runtime is None or tensorflow_runtime is None:
        return TensorFlowGpuProbe(
            available=False,
            reason="tensorcircuit/tensorflow unavailable",
            visible_gpus=(),
            selected_device="",
        )

    try:
        devices = tensorflow_runtime.config.list_physical_devices("GPU")
    except Exception as exc:
        return TensorFlowGpuProbe(
            available=False,
            reason=f"failed to list GPUs: {exc}",
            visible_gpus=(),
            selected_device="",
        )

    visible_gpus = tuple(str(device) for device in devices)
    if not visible_gpus:
        return TensorFlowGpuProbe(
            available=False,
            reason="no visible GPUs",
            visible_gpus=(),
            selected_device="",
        )

    try:
        with tensorflow_runtime.device("/GPU:0"):
            tensor = tensorflow_runtime.identity(
                tensorflow_runtime.constant(
                    [1.0], dtype=tensorflow_runtime.float32
                )
            )
        selected_device = str(getattr(tensor, "device", ""))
    except Exception as exc:
        return TensorFlowGpuProbe(
            available=False,
            reason=f"GPU probe op failed: {exc}",
            visible_gpus=visible_gpus,
            selected_device="",
        )

    if "GPU" not in selected_device.upper():
        return TensorFlowGpuProbe(
            available=False,
            reason="probe op did not execute on GPU",
            visible_gpus=visible_gpus,
            selected_device=selected_device,
        )

    return TensorFlowGpuProbe(
        available=True,
        reason="ok",
        visible_gpus=visible_gpus,
        selected_device=selected_device,
    )


def get_tensorflow_gpu_probe(force_refresh: bool = False) -> TensorFlowGpuProbe:
    global _TENSORFLOW_GPU_PROBE_CACHE
    if force_refresh or _TENSORFLOW_GPU_PROBE_CACHE is None:
        _TENSORFLOW_GPU_PROBE_CACHE = _probe_tensorflow_gpu()
    return _TENSORFLOW_GPU_PROBE_CACHE


def _describe_jax_device(value: Any) -> str:
    if value is None:
        return ""
    devices_fn = getattr(value, "devices", None)
    if callable(devices_fn):
        try:
            devices = tuple(str(device) for device in devices_fn())
        except TypeError:
            devices = tuple(str(device) for device in devices_fn)
        if devices:
            return ",".join(devices)
    device_attr = getattr(value, "device", "")
    if callable(device_attr):
        try:
            device_attr = device_attr()
        except TypeError:
            device_attr = ""
    return str(device_attr)


def _probe_jax_backend() -> JaxBackendProbe:
    if jax is None or jnp is None:
        return JaxBackendProbe(
            available=False,
            reason="jax unavailable",
            visible_devices=(),
            selected_device="",
            default_platform="",
        )

    try:
        devices = tuple(jax.devices())
    except Exception as exc:
        return JaxBackendProbe(
            available=False,
            reason=f"failed to list devices: {exc}",
            visible_devices=(),
            selected_device="",
            default_platform="",
        )

    if not devices:
        return JaxBackendProbe(
            available=False,
            reason="no visible devices",
            visible_devices=(),
            selected_device="",
            default_platform="",
        )

    try:
        sample = jnp.asarray([1.0], dtype=jnp.float32)
        selected_device = _describe_jax_device(sample)
        default_platform = str(jax.default_backend())
    except Exception as exc:
        return JaxBackendProbe(
            available=False,
            reason=f"probe op failed: {exc}",
            visible_devices=tuple(str(device) for device in devices),
            selected_device="",
            default_platform="",
        )

    return JaxBackendProbe(
        available=True,
        reason=f"ok ({default_platform})",
        visible_devices=tuple(str(device) for device in devices),
        selected_device=selected_device,
        default_platform=default_platform,
    )


def get_jax_backend_probe(force_refresh: bool = False) -> JaxBackendProbe:
    global _JAX_BACKEND_PROBE_CACHE
    if force_refresh or _JAX_BACKEND_PROBE_CACHE is None:
        _JAX_BACKEND_PROBE_CACHE = _probe_jax_backend()
    return _JAX_BACKEND_PROBE_CACHE


class Exp2Oracle:
    """Deterministic Exp2 oracle with per-circuit caching for tier escalation."""

    def __init__(
        self,
        base_seed: int,
        max_m: int,
        sigma: float,
        backend: str = "auto",
        hybrid_min_qubits: int = 7,
        hybrid_min_m: int = 5000,
        collect_diagnostics: bool = False,
        tensorcircuit_dtype: str = "complex128",
    ) -> None:
        if max_m < 2:
            raise ValueError("max_m must be >= 2")
        if max_m % 2 == 1:
            max_m -= 1
        self.base_seed = int(base_seed)
        self.max_m = int(max_m)
        self.sigma = float(sigma)
        self._requested_backend = str(backend)
        self.collect_diagnostics = bool(collect_diagnostics)
        self.tensorcircuit_dtype = self._normalize_tensorcircuit_dtype(
            tensorcircuit_dtype
        )
        if self._requested_backend in {"numpy", "jax"}:
            self._tensor_gpu_probe = TensorFlowGpuProbe(
                available=False,
                reason="tensor backend not requested",
                visible_gpus=(),
                selected_device="",
            )
        else:
            self._tensor_gpu_probe = get_tensorflow_gpu_probe()
        self._tensor_backend_available = bool(self._tensor_gpu_probe.available)
        if self._requested_backend == "jax":
            self._jax_backend_probe = get_jax_backend_probe()
        else:
            self._jax_backend_probe = JaxBackendProbe(
                available=False,
                reason="jax backend not requested",
                visible_devices=(),
                selected_device="",
                default_platform="",
            )
        self._jax_backend_available = bool(self._jax_backend_probe.available)
        self._backend_mode = self._resolve_backend_mode(str(backend))
        self.hybrid_min_qubits = int(hybrid_min_qubits)
        self.hybrid_min_m = int(hybrid_min_m)
        if self.hybrid_min_qubits < 1:
            raise ValueError("hybrid_min_qubits must be >= 1")
        if self.hybrid_min_m < 2:
            raise ValueError("hybrid_min_m must be >= 2")
        self.backend_name = self._resolve_initial_backend_name()
        self._tensor_backend_failed = False

        self._sample_seed_schedule: dict[int, np.ndarray] = {}
        self._uniform_samples: dict[int, np.ndarray] = {}
        self._cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._compiled_probability_runners: dict[
            tuple[int, tuple[tuple[str, tuple[int, ...]], ...]], Any
        ] = {}
        self._compiled_jax_probability_runners: dict[
            tuple[str, int, int, int, str], Any
        ] = {}
        self._diagnostics: dict[str, Any] = {
            "backend_requested": self._requested_backend,
            "backend_selected": self.backend_name,
            "tensor_probe_available": bool(self._tensor_gpu_probe.available),
            "tensor_probe_reason": str(self._tensor_gpu_probe.reason),
            "visible_gpus": list(self._tensor_gpu_probe.visible_gpus),
            "selected_device": str(self._tensor_gpu_probe.selected_device),
            "tensorcircuit_dtype": self.tensorcircuit_dtype,
            "tensor_runner_build_count": 0,
            "tensor_runner_cache_hits": 0,
            "tensor_runner_build_seconds": 0.0,
            "jax_probe_available": bool(self._jax_backend_probe.available),
            "jax_probe_reason": str(self._jax_backend_probe.reason),
            "jax_visible_devices": list(self._jax_backend_probe.visible_devices),
            "jax_selected_device": str(self._jax_backend_probe.selected_device),
            "jax_default_platform": str(self._jax_backend_probe.default_platform),
            "jax_runner_build_count": 0,
            "jax_runner_cache_hits": 0,
            "jax_runner_build_seconds": 0.0,
            "parameter_batch_seconds": 0.0,
            "tensor_execute_seconds": 0.0,
            "jax_execute_seconds": 0.0,
            "numpy_execute_seconds": 0.0,
            "fallback_to_numpy_count": 0,
            "last_tensor_device": "",
            "last_jax_device": "",
        }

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
                "h_terms": np.empty(0, dtype=np.float64),
                "computed_samples": 0,
            }
        entry = self._cache[key]

        computed_samples = int(entry["computed_samples"])
        if computed_samples < m_eff:
            seeds = self._sample_seed_schedule[num_qubits][computed_samples:m_eff]
            probs = self._sample_probabilities_batch(
                gate_list=gate_list,
                num_qubits=num_qubits,
                seeds=seeds,
                requested_m=m_eff,
            )
            new_terms = _linear_time_mmd_terms(
                probs,
                self._uniform_samples[num_qubits][computed_samples:m_eff],
                self.sigma,
            )
            if len(entry["h_terms"]) == 0:
                entry["h_terms"] = new_terms
            else:
                entry["h_terms"] = np.concatenate([entry["h_terms"], new_terms], axis=0)
            entry["computed_samples"] = int(m_eff)

        needed_blocks = m_eff // 2
        return np.array(entry["h_terms"][:needed_blocks], dtype=np.float64, copy=False)

    def diagnostics_snapshot(self) -> dict[str, Any]:
        out = dict(self._diagnostics)
        out["backend_selected"] = self.backend_name
        out["visible_gpus"] = list(out["visible_gpus"])
        out["jax_visible_devices"] = list(out["jax_visible_devices"])
        selected_backend = str(out["backend_selected"])
        out["runner_build_count"] = int(
            out["tensor_runner_build_count"] + out["jax_runner_build_count"]
        )
        out["runner_cache_hits"] = int(
            out["tensor_runner_cache_hits"] + out["jax_runner_cache_hits"]
        )
        out["runner_build_seconds"] = float(
            out["tensor_runner_build_seconds"] + out["jax_runner_build_seconds"]
        )
        out["backend_execute_seconds"] = float(
            out["tensor_execute_seconds"]
            + out["jax_execute_seconds"]
            + out["numpy_execute_seconds"]
        )
        if selected_backend == "jax":
            out["probe_available"] = bool(out["jax_probe_available"])
            out["probe_reason"] = str(out["jax_probe_reason"])
            out["last_backend_device"] = str(out["last_jax_device"])
        elif selected_backend == "numpy":
            out["probe_available"] = False
            out["probe_reason"] = "numpy backend does not probe accelerators"
            out["last_backend_device"] = "cpu"
        else:
            out["probe_available"] = bool(out["tensor_probe_available"])
            out["probe_reason"] = str(out["tensor_probe_reason"])
            out["last_backend_device"] = (
                str(out["last_tensor_device"]) if out["last_tensor_device"] else "cpu"
            )
        return out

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

    def _resolve_backend_mode(self, backend: str) -> str:
        if backend not in {"auto", "numpy", "tensorcircuit", "hybrid", "jax"}:
            raise ValueError(f"Unsupported Exp2 backend: {backend}")
        if backend == "tensorcircuit" and not self._tensor_backend_available:
            raise RuntimeError(
                "tensorcircuit backend requested but GPU probe failed: "
                f"{self._tensor_gpu_probe.reason}"
            )
        if backend == "jax" and not self._jax_backend_available:
            raise RuntimeError(
                "jax backend requested but unavailable: "
                f"{self._jax_backend_probe.reason}"
            )
        return backend

    def _resolve_initial_backend_name(self) -> str:
        if self._backend_mode == "auto":
            return "tensorcircuit" if self._tensor_backend_available else "numpy"
        if self._backend_mode == "hybrid":
            return "numpy"
        return self._backend_mode

    def _active_backend_name(self, num_qubits: int, requested_m: int) -> str:
        if self._backend_mode == "jax":
            return "jax"
        if self._backend_mode == "tensorcircuit":
            return "tensorcircuit"
        if self._backend_mode == "numpy":
            return "numpy"
        if self._tensor_backend_failed or not self._tensor_backend_available:
            return "numpy"
        if self._backend_mode == "auto":
            return "tensorcircuit"
        if (
            int(num_qubits) >= self.hybrid_min_qubits
            and int(requested_m) >= self.hybrid_min_m
        ):
            return "tensorcircuit"
        return "numpy"

    @staticmethod
    def _normalize_tensorcircuit_dtype(dtype_name: str) -> str:
        normalized = str(dtype_name).strip().lower()
        if normalized not in {"complex128", "complex64"}:
            raise ValueError(f"Unsupported TensorCircuit dtype: {dtype_name}")
        return normalized

    def _diag_add(self, key: str, value: float | int) -> None:
        self._diagnostics[key] = self._diagnostics.get(key, 0) + value

    def _diag_set(self, key: str, value: Any) -> None:
        self._diagnostics[key] = value

    def _sample_probabilities_batch(
        self,
        gate_list: list[dict[str, Any]],
        num_qubits: int,
        seeds: np.ndarray,
        requested_m: int,
    ) -> np.ndarray:
        if len(seeds) == 0:
            return np.empty((0, 2**num_qubits), dtype=np.float64)
        self.backend_name = self._active_backend_name(num_qubits, requested_m)
        self._diag_set("backend_selected", self.backend_name)
        if self.backend_name == "jax":
            return self._sample_probabilities_batch_jax(gate_list, num_qubits, seeds)
        if self.backend_name == "tensorcircuit":
            try:
                return self._sample_probabilities_batch_tensorcircuit(
                    gate_list, num_qubits, seeds
                )
            except Exception:
                if self._requested_backend == "tensorcircuit":
                    raise
                self.backend_name = "numpy"
                self._tensor_backend_failed = True
                self._diag_add("fallback_to_numpy_count", 1)
                self._diag_set("backend_selected", self.backend_name)
        start = time.perf_counter() if self.collect_diagnostics else None
        probs = _sample_probabilities_for_seeds_numpy(gate_list, num_qubits, seeds)
        if start is not None:
            self._diag_add("numpy_execute_seconds", time.perf_counter() - start)
        return probs

    def _sample_parameter_batch(
        self, gate_list: list[dict[str, Any]], seeds: np.ndarray
    ) -> np.ndarray:
        start = time.perf_counter() if self.collect_diagnostics else None
        param_count = 3 * sum(1 for gate in gate_list if gate["name"] == "U3")
        if param_count == 0:
            out = np.empty((len(seeds), 0), dtype=np.float64)
            if start is not None:
                self._diag_add("parameter_batch_seconds", time.perf_counter() - start)
            return out

        out = np.empty((len(seeds), param_count), dtype=np.float64)
        for idx, seed in enumerate(seeds):
            rng = np.random.default_rng(int(seed))
            out[idx] = rng.uniform(-2.0 * np.pi, 2.0 * np.pi, size=param_count)
        if start is not None:
            self._diag_add("parameter_batch_seconds", time.perf_counter() - start)
        return out

    def _sample_probabilities_batch_jax(
        self, gate_list: list[dict[str, Any]], num_qubits: int, seeds: np.ndarray
    ) -> np.ndarray:
        if jax is None or jnp is None:
            raise RuntimeError("jax backend requested but unavailable: jax unavailable")

        encoded = self._encode_jax_generic_circuit(gate_list, num_qubits)
        params = self._sample_parameter_batch(gate_list, seeds)
        max_param_count = 3 * int(encoded["padded_gate_count"])
        if int(params.shape[1]) > max_param_count:
            raise RuntimeError("JAX parameter batch exceeds generic runner shape")
        padded_params = np.zeros((len(seeds), max_param_count), dtype=np.float64)
        if params.shape[1]:
            padded_params[:, : int(params.shape[1])] = params
        signature = (
            "generic",
            int(num_qubits),
            int(encoded["padded_gate_count"]),
            int(len(seeds)),
            self.tensorcircuit_dtype,
        )
        runner = self._compiled_jax_probability_runners.get(signature)
        if runner is None:
            build_start = time.perf_counter() if self.collect_diagnostics else None
            runner = self._build_jax_generic_runner(
                num_qubits=num_qubits,
                padded_gate_count=int(encoded["padded_gate_count"]),
                batch_size=int(len(seeds)),
            )
            if build_start is not None:
                self._diag_add(
                    "jax_runner_build_seconds", time.perf_counter() - build_start
                )
            self._diag_add("jax_runner_build_count", 1)
            self._compiled_jax_probability_runners[signature] = runner
        else:
            self._diag_add("jax_runner_cache_hits", 1)

        real_dtype = self._jax_real_dtype()
        op_codes = jnp.asarray(encoded["op_codes"], dtype=jnp.int32)
        q0 = jnp.asarray(encoded["q0"], dtype=jnp.int32)
        q1 = jnp.asarray(encoded["q1"], dtype=jnp.int32)
        param_offsets = jnp.asarray(encoded["param_offsets"], dtype=jnp.int32)
        param_batch = jnp.asarray(padded_params, dtype=real_dtype)
        exec_start = time.perf_counter() if self.collect_diagnostics else None
        probs = runner(op_codes, q0, q1, param_offsets, param_batch)
        probs = jax.block_until_ready(probs)
        if exec_start is not None:
            self._diag_add("jax_execute_seconds", time.perf_counter() - exec_start)
        self._diag_set("last_jax_device", _describe_jax_device(probs))
        return np.asarray(jax.device_get(probs), dtype=np.float64)

    def _encode_jax_generic_circuit(
        self, gate_list: list[dict[str, Any]], num_qubits: int
    ) -> dict[str, np.ndarray | int]:
        padded_gate_count = max(1, _next_power_of_two(len(gate_list)))
        op_codes = np.zeros(padded_gate_count, dtype=np.int32)
        q0 = np.zeros(padded_gate_count, dtype=np.int32)
        q1 = np.zeros(padded_gate_count, dtype=np.int32)
        param_offsets = np.zeros(padded_gate_count, dtype=np.int32)

        param_offset = 0
        for idx, gate in enumerate(gate_list):
            gate_name = str(gate["name"])
            if gate_name == "U3":
                op_codes[idx] = 1
                q0[idx] = int(gate["act_on"][0])
                param_offsets[idx] = int(param_offset)
                param_offset += 3
                continue
            if gate_name == "CZ":
                op_codes[idx] = 2
                q0[idx] = int(gate["act_on"][0])
                q1[idx] = int(gate["act_on"][1])
                continue
            raise ValueError(f"Unsupported gate type in Exp2 estimator: {gate_name}")

        return {
            "padded_gate_count": int(padded_gate_count),
            "op_codes": op_codes,
            "q0": q0,
            "q1": q1,
            "param_offsets": param_offsets,
        }

    def _jax_real_dtype(self) -> Any:
        if jnp is None:
            raise RuntimeError("jax backend requested but unavailable: jax unavailable")
        return jnp.float64 if self.tensorcircuit_dtype == "complex128" else jnp.float32

    def _jax_complex_dtype(self) -> Any:
        if jnp is None:
            raise RuntimeError("jax backend requested but unavailable: jax unavailable")
        return (
            jnp.complex128
            if self.tensorcircuit_dtype == "complex128"
            else jnp.complex64
        )

    def _build_jax_runner(
        self,
        gate_list: list[dict[str, Any]],
        num_qubits: int,
        batch_size: int,
        param_count: int,
    ) -> Any:
        if jax is None or jnp is None:
            raise RuntimeError("jax backend requested but unavailable: jax unavailable")

        real_dtype = self._jax_real_dtype()
        complex_dtype = self._jax_complex_dtype()
        initial_state = jnp.zeros((2**num_qubits,), dtype=complex_dtype).at[0].set(
            jnp.asarray(1.0 + 0.0j, dtype=complex_dtype)
        )
        imag_unit = jnp.asarray(1j, dtype=complex_dtype)
        compiled_gates: list[tuple[str, Any, Any]] = []
        param_offset = 0
        for gate in gate_list:
            gate_name = str(gate["name"])
            if gate_name == "U3":
                compiled_gates.append(
                    ("U3", int(gate["act_on"][0]), int(param_offset))
                )
                param_offset += 3
                continue
            if gate_name == "CZ":
                phase_mask = jnp.asarray(
                    _cz_phase_mask(
                        num_qubits,
                        int(gate["act_on"][0]),
                        int(gate["act_on"][1]),
                        dtype=np.complex128,
                    ),
                    dtype=complex_dtype,
                )
                compiled_gates.append(("CZ", phase_mask, None))
                continue
            raise ValueError(f"Unsupported gate type in Exp2 estimator: {gate_name}")

        def apply_single_qubit(state: Any, mat: Any, qubit: int) -> Any:
            tensor = jnp.reshape(state, (2,) * num_qubits)
            tensor = jnp.moveaxis(tensor, qubit, 0)
            tensor = jnp.reshape(tensor, (2, -1))
            top = (mat[0, 0] * tensor[0]) + (mat[0, 1] * tensor[1])
            bottom = (mat[1, 0] * tensor[0]) + (mat[1, 1] * tensor[1])
            tensor = jnp.stack([top, bottom], axis=0)
            tensor = jnp.reshape(tensor, (2,) + (2,) * (num_qubits - 1))
            tensor = jnp.moveaxis(tensor, 0, qubit)
            return jnp.reshape(tensor, (-1,))

        def u3_matrix(params: Any, offset: int) -> Any:
            theta = jnp.asarray(params[offset], dtype=real_dtype)
            phi = jnp.asarray(params[offset + 1], dtype=real_dtype)
            lam = jnp.asarray(params[offset + 2], dtype=real_dtype)
            c = jnp.cos(theta / 2.0).astype(complex_dtype)
            s = jnp.sin(theta / 2.0).astype(complex_dtype)
            exp_lam = jnp.exp(imag_unit * lam)
            exp_phi = jnp.exp(imag_unit * phi)
            exp_phi_lam = jnp.exp(imag_unit * (phi + lam))
            return jnp.stack(
                [
                    jnp.stack([c, -(exp_lam * s)]),
                    jnp.stack([exp_phi * s, exp_phi_lam * c]),
                ]
            )

        def circuit_runner(params: Any) -> Any:
            state = initial_state
            for gate_name, gate_meta, maybe_offset in compiled_gates:
                if gate_name == "U3":
                    state = apply_single_qubit(
                        state,
                        u3_matrix(params, int(maybe_offset)),
                        int(gate_meta),
                    )
                    continue
                state = state * gate_meta
            probs = jnp.real(state * jnp.conj(state))
            probs = probs / jnp.sum(probs)
            return probs.astype(real_dtype)

        runner = jax.jit(jax.vmap(circuit_runner, in_axes=0))
        dummy_params = jnp.zeros((batch_size, param_count), dtype=real_dtype)
        jax.block_until_ready(runner(dummy_params))
        return runner

    def _build_jax_generic_runner(
        self,
        num_qubits: int,
        padded_gate_count: int,
        batch_size: int,
    ) -> Any:
        if jax is None or jnp is None:
            raise RuntimeError("jax backend requested but unavailable: jax unavailable")

        real_dtype = self._jax_real_dtype()
        complex_dtype = self._jax_complex_dtype()
        state_dim = 2**int(num_qubits)
        initial_state = jnp.zeros((state_dim,), dtype=complex_dtype).at[0].set(
            jnp.asarray(1.0 + 0.0j, dtype=complex_dtype)
        )
        imag_unit = jnp.asarray(1j, dtype=complex_dtype)

        basis = np.arange(state_dim, dtype=np.int64)
        low_indices = []
        high_indices = []
        for qubit in range(int(num_qubits)):
            bit = int(num_qubits) - 1 - int(qubit)
            low = basis[((basis >> bit) & 1) == 0]
            low_indices.append(low)
            high_indices.append(low | (1 << bit))
        low_indices_jax = jnp.asarray(np.stack(low_indices, axis=0), dtype=jnp.int32)
        high_indices_jax = jnp.asarray(np.stack(high_indices, axis=0), dtype=jnp.int32)

        cz_masks = np.empty(
            (int(num_qubits), int(num_qubits), state_dim), dtype=np.complex128
        )
        for q0_idx in range(int(num_qubits)):
            for q1_idx in range(int(num_qubits)):
                if q0_idx == q1_idx:
                    cz_masks[q0_idx, q1_idx] = np.ones(state_dim, dtype=np.complex128)
                else:
                    cz_masks[q0_idx, q1_idx] = _cz_phase_mask(
                        int(num_qubits), q0_idx, q1_idx, dtype=np.complex128
                    )
        cz_masks_jax = jnp.asarray(cz_masks, dtype=complex_dtype)

        def apply_u3(state: Any, params: Any, qubit: Any, offset: Any) -> Any:
            theta = jnp.asarray(params[offset], dtype=real_dtype)
            phi = jnp.asarray(params[offset + 1], dtype=real_dtype)
            lam = jnp.asarray(params[offset + 2], dtype=real_dtype)
            c = jnp.cos(theta / 2.0).astype(complex_dtype)
            s = jnp.sin(theta / 2.0).astype(complex_dtype)
            exp_lam = jnp.exp(imag_unit * lam)
            exp_phi = jnp.exp(imag_unit * phi)
            exp_phi_lam = jnp.exp(imag_unit * (phi + lam))

            low = low_indices_jax[qubit]
            high = high_indices_jax[qubit]
            low_state = state[low]
            high_state = state[high]
            new_low = (c * low_state) - (exp_lam * s * high_state)
            new_high = (exp_phi * s * low_state) + (exp_phi_lam * c * high_state)
            state = state.at[low].set(new_low)
            return state.at[high].set(new_high)

        def apply_cz(state: Any, q0_value: Any, q1_value: Any) -> Any:
            return state * cz_masks_jax[q0_value, q1_value]

        def circuit_runner(
            op_codes: Any,
            q0: Any,
            q1: Any,
            param_offsets: Any,
            params: Any,
        ) -> Any:
            def step(state: Any, gate_info: tuple[Any, Any, Any, Any]) -> tuple[Any, None]:
                op_code, q0_value, q1_value, param_offset = gate_info

                def keep(current: Any) -> Any:
                    return current

                def run_u3(current: Any) -> Any:
                    return apply_u3(current, params, q0_value, param_offset)

                def run_cz(current: Any) -> Any:
                    return apply_cz(current, q0_value, q1_value)

                state_next = jax.lax.switch(op_code, (keep, run_u3, run_cz), state)
                return state_next, None

            final_state, _ = jax.lax.scan(
                step, initial_state, (op_codes, q0, q1, param_offsets)
            )
            probs = jnp.real(final_state * jnp.conj(final_state))
            probs = probs / jnp.sum(probs)
            return probs.astype(real_dtype)

        runner = jax.jit(jax.vmap(circuit_runner, in_axes=(None, None, None, None, 0)))
        dummy_ops = jnp.zeros((int(padded_gate_count),), dtype=jnp.int32)
        dummy_q = jnp.zeros((int(padded_gate_count),), dtype=jnp.int32)
        dummy_offsets = jnp.zeros((int(padded_gate_count),), dtype=jnp.int32)
        dummy_params = jnp.zeros(
            (int(batch_size), 3 * int(padded_gate_count)), dtype=real_dtype
        )
        jax.block_until_ready(
            runner(dummy_ops, dummy_q, dummy_q, dummy_offsets, dummy_params)
        )
        return runner

    def _sample_probabilities_batch_tensorcircuit(
        self, gate_list: list[dict[str, Any]], num_qubits: int, seeds: np.ndarray
    ) -> np.ndarray:
        tensorcircuit_runtime, tensorflow_runtime = _load_tensor_runtime()
        if tensorcircuit_runtime is None or tensorflow_runtime is None:
            raise RuntimeError("tensorcircuit backend requested but unavailable")
        tc.set_backend("tensorflow")
        tc.set_dtype(self.tensorcircuit_dtype)

        signature = (int(num_qubits), _circuit_signature(gate_list))
        runner = self._compiled_probability_runners.get(signature)
        if runner is None:
            build_start = time.perf_counter() if self.collect_diagnostics else None
            runner = self._build_tensorcircuit_runner(gate_list, num_qubits)
            if build_start is not None:
                self._diag_add(
                    "tensor_runner_build_seconds", time.perf_counter() - build_start
                )
            self._diag_add("tensor_runner_build_count", 1)
            self._compiled_probability_runners[signature] = runner
        else:
            self._diag_add("tensor_runner_cache_hits", 1)

        params = self._sample_parameter_batch(gate_list, seeds)
        param_batch = tf.convert_to_tensor(params, dtype=getattr(tf, tc.rdtypestr))
        exec_start = time.perf_counter() if self.collect_diagnostics else None
        probs = runner(param_batch)
        if exec_start is not None:
            self._diag_add("tensor_execute_seconds", time.perf_counter() - exec_start)
        self._diag_set("last_tensor_device", str(getattr(probs, "device", "")))
        return np.array(probs, dtype=np.float64)

    def _build_tensorcircuit_runner(
        self, gate_list: list[dict[str, Any]], num_qubits: int
    ) -> Any:
        def circuit_runner(params: Any) -> Any:
            circuit = tc.Circuit(num_qubits)
            param_idx = 0
            for gate in gate_list:
                if gate["name"] == "U3":
                    qubit = int(gate["act_on"][0])
                    circuit.u(
                        qubit,
                        theta=params[param_idx],
                        phi=params[param_idx + 1],
                        lbd=params[param_idx + 2],
                    )
                    param_idx += 3
                elif gate["name"] == "CZ":
                    circuit.cz(int(gate["act_on"][0]), int(gate["act_on"][1]))
                else:
                    raise ValueError(
                        f"Unsupported gate type in Exp2 estimator: {gate['name']}"
                    )
            probs = circuit.probability()
            return tf.cast(tf.math.real(probs), dtype=tf.float64)

        return tc.backend.vmap(circuit_runner, vectorized_argnums=0)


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
