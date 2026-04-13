## Description

This repository serves as a pipeline for training and evaluating Transformer models on expressibility estimation tasks.

### Usage

The configuration for each dataset/model can be found in the _config.py_ file.

The generated circuits with 4 qubit are provided in the folder _GeneratedCircuits/qubit-4/list_cir/_

Expressibility of the 4 qubit generated circuits can be found in the folders _qubit-4/Expressibility_KL_, _qubit-4/Expressibility_MMD_ and _qubit-4/Expressibility_MMD_Noisy_

Graph Encoding of the circuits with four expressibility measures can be found in the folders _Graph_KL_, _Graph_KL_R_，_Graph_MMD_，_Graph_MMD_Noisy_

To run the experiments and generate datasets, please refer to the commands below:

```bash
# Circuit Generation
python ArchitectureGenerator_0.py
# Expressibility Calculation
python ExpressibilityCalculation_1.py
# Graph Encoding
python List2Graph_2.py
```
### Transformer

```bash
# Expressibilty Prediction by Transformer
python TransformerExpressibility_3.py
```

### V0 Pairwise Exp2 Dataset Pipeline

A new isolated pipeline is available at `scripts/build_v0_dataset.py`.
It writes artifacts to `artifacts/v0_exp2_ranking/` by default and does not modify legacy `GeneratedCircuits/` outputs. The V0.1 pipeline emits `circuits.parquet`, `ranking_pairs.parquet`, and `equivalence_pairs.parquet`.

```bash
# End-to-end build (generate -> estimate -> split -> pairs -> gold-audit -> baseline)
python scripts/build_v0_dataset.py run-all

# Individual stages
python scripts/build_v0_dataset.py generate-circuits
python scripts/build_v0_dataset.py estimate-exp2
python scripts/build_v0_dataset.py split
python scripts/build_v0_dataset.py build-pairs
python scripts/build_v0_dataset.py gold-audit
python scripts/build_v0_dataset.py baseline
python scripts/build_v0_dataset.py re-audit
python scripts/build_v0_dataset.py validate
```

Optional overrides:

```bash
python scripts/build_v0_dataset.py run-all --artifact-root artifacts/v0_custom --global-seed 12345
python scripts/build_v0_dataset.py run-all --include-qubit-8
python scripts/build_v0_dataset.py run-all --artifact-root artifacts/v0.1_hard
```

Hard-mode per-qubit policy overrides still flow through `--config-json`. Example:

```json
{
  "artifact_root": "artifacts/v0.1_hard",
  "exp2_estimate_backend": "numpy",
  "exp2_pair_backend": "hybrid",
  "exp2_gold_backend": "hybrid",
  "exp2_reaudit_backend": "hybrid",
  "exp2_hybrid_min_qubits": 7,
  "exp2_hybrid_min_m": 5000,
  "window_tiers_by_qubits": {
    "4": [[2, 2], [2, 3], [3, 2], [3, 3]],
    "5": [[2, 2], [2, 3], [3, 2], [3, 3]]
  },
  "window_gate_fraction_cap_by_qubits": {
    "4": 0.35,
    "5": 0.25
  },
  "uncertain_retry_m_tiers_by_qubits": {
    "4": [2000, 5000],
    "5": [2000, 5000]
  }
}
```

```bash
python scripts/build_v0_dataset.py run-all --config-json hard_mode.json
```

The pipeline does not use `auto` backend selection. Use explicit `numpy`,
`tensorcircuit`, `jax`, or `hybrid` stage policies instead.

To force JAX on the expensive stages while leaving the cheap estimate stage on NumPy:

```json
{
  "exp2_estimate_backend": "numpy",
  "exp2_pair_backend": "jax",
  "exp2_gold_backend": "jax",
  "exp2_reaudit_backend": "jax"
}
```

Benchmark Exp2 backends:

```bash
python scripts/benchmark_exp2_backend.py --qubits 4,6,7 --m-values 200,1000,5000 --warmups 1 --repeats 3
```

### GPU Runtime Notes

The batched Exp2 backend in `v0_dataset/exp2.py` can use `tensorcircuit` with TensorFlow.
For GPU execution inside the project virtualenv, install TensorFlow with bundled CUDA wheels:

```bash
uv pip install --python .venv/bin/python 'tensorflow[and-cuda]'
```

The CUDA shared libraries from the `nvidia-*` wheels must be visible via `LD_LIBRARY_PATH`.
The local `.venv/bin/activate` script has been patched to prepend the required
`site-packages/nvidia/*/lib` directories automatically on activation.

Validate GPU visibility after `source .venv/bin/activate`:

```bash
python - <<'PY'
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
PY
```

### TensorCircuit Compatibility Note

`tensorcircuit==0.12.0` is not fully compatible with `numpy==2.4.x` out of the box.
In the current local environment, a small hotfix was required inside `.venv/`:

- replace `np.reshape(..., newshape=...)` with `np.reshape(..., shape=...)`
- replace `np.ComplexWarning` with `np.exceptions.ComplexWarning`

Those edits are local-only because `.venv/` is git-ignored. If the virtualenv is rebuilt,
the compatibility patch must be reapplied unless the upstream package is fixed or the
dependency stack is pinned to a compatible NumPy release.
