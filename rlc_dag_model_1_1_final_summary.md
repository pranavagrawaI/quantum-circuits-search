# RLC-DAG Model 1.1 Final Summary

Date: 2026-04-14

Artifact root: `artifacts/v0_q4_q9_jax_merged`

Target: `ranking_pairs.parquet`, `status == accepted`

Primary model: RLC-DAG A2

A2 features:

- gate type one-hot
- causal shortest-path distance bias
- normalized in/out degree
- 3-hop lightcone qubit count

## Decision

Freeze A2 as Model 1.1.

Do not tune further on this artifact or its current test splits.

## Mixed-Split Result

Split: existing pair split.

Accepted pairs:

| split | pairs |
| --- | ---: |
| train | 11200 |
| val | 2390 |
| test | 2410 |

Main aggregate:

| model | seeds | final test AUROC | best-val-selected test AUROC |
| --- | ---: | ---: | ---: |
| A2 | 3 | 0.8604 +/- 0.0035 | 0.8600 +/- 0.0029 |
| A3 | 3 | 0.8479 +/- 0.0161 | 0.8482 +/- 0.0162 |

Scalar leakage baselines:

| baseline | test AUROC |
| --- | ---: |
| pair-table deltas GBDT | 0.5926 |
| joined scalar DAG GBDT | 0.7135 |

Controls:

| control | test AUROC |
| --- | ---: |
| A0 no-learning, lr=0 | 0.4928 |
| A0 shuffled train labels | 0.5462 +/- 0.0454 |

Interpretation:

A2 beats the strongest mixed-split scalar baseline by about `+0.1469` AUROC.
The result is not explained by trivial size deltas, random initialization, or
direct label leakage.

## Q-Holdout Result

Split:

| split | qubits | pairs |
| --- | --- | ---: |
| train | q4-q7 | 10666 |
| val | q8 | 2667 |
| test | q9 | 2667 |

Primary q-holdout A2:

| seed | best epoch | val q8 AUROC | test q9 AUROC |
| ---: | ---: | ---: | ---: |
| 20260307 | 36 | 0.8702 | 0.8766 |
| 20260308 | 44 | 0.8498 | 0.8498 |
| 20260309 | 39 | 0.8713 | 0.8742 |

Aggregate:

| model | seeds | final test q9 AUROC | best-val-selected test q9 AUROC |
| --- | ---: | ---: | ---: |
| A2 | 3 | 0.8671 +/- 0.0149 | 0.8669 +/- 0.0148 |

Q-holdout scalar baselines:

| baseline | val q8 AUROC | test q9 AUROC |
| --- | ---: | ---: |
| pair-table deltas GBDT | 0.5705 | 0.5556 |
| joined scalar DAG GBDT | 0.6811 | 0.6678 |

Q-holdout graph controls:

| control | seeds | final test q9 AUROC | best-val-selected test q9 AUROC |
| --- | ---: | ---: | ---: |
| A0 true labels | 3 | 0.7579 +/- 0.0663 | 0.7577 +/- 0.0666 |
| A2 shuffled train labels | 3 | 0.6470 +/- 0.0345 | 0.6807 +/- 0.0522 |
| A0 no-learning, lr=0 | 1 | 0.5306 | 0.5306 |

Interpretation:

A2 survives upward qubit-count holdout. Its q9 zero-shot AUROC is essentially
at mixed-split level and beats the q-holdout joined scalar baseline by about
`+0.1991` AUROC.

A0 remains strong, so causal SPD topology carries real signal by itself. A2
adds a stable lift through the 3-hop lightcone count.

The shuffled-label q-holdout control has a noisy validation-selected floor:
final test AUROC is `0.6470`, while best-val-selected test AUROC is `0.6807`.
Both are well below true-label A2.

## Final Claim

RLC-DAG A2 learns topological signal that is not reducible to scalar structural
summaries and transfers from q4-q7 training to q9 testing.

Supported claims:

- learned graph topology beats scalar leakage baselines
- A2 is better than A0, so lightcone count adds useful information
- q-holdout performance does not collapse under upward qubit extrapolation
- no-learning and shuffled-label controls do not explain the true-label result

Unsupported claims:

- universal scaling beyond q9
- robustness to different circuit generators
- robustness to non-nearest-neighbor or different connectivity regimes
- A2 optimality beyond this artifact

## Frozen Artifacts

Mixed-split summaries:

- `artifacts/v0_q4_q9_jax_merged/model_runs_multiseed/summary.csv`
- `artifacts/v0_q4_q9_jax_merged/model_runs_multiseed/summary_aggregate.csv`
- `artifacts/v0_q4_q9_jax_merged/model_runs_multiseed/summary.md`

Q-holdout A2 summaries:

- `artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_cuda/summary.csv`
- `artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_cuda/summary_aggregate.csv`
- `artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_cuda/summary.md`

Q-holdout controls:

- `artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_overnight/graph_summary.csv`
- `artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_overnight/graph_summary_aggregate.csv`
- `artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_overnight/graph_summary.md`
- `artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_overnight/baselines/`

## Next Experiment

Start Model 1.2 only on a new artifact or a predeclared new split.

Best next dataset change:

- vary connectivity beyond nearest-neighbor CZ
- preserve q-holdout evaluation
- rerun scalar leakage baselines first

Do not use the current q9 test results for more architecture selection.
