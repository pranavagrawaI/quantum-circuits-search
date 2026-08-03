## Aggregates

| split_mode | ablation | label_mode | lr | runs | completed_runs | seeds | final_val_auroc_mean | final_val_auroc_std | best_val_auroc_mean | best_val_auroc_std | final_test_auroc_mean | final_test_auroc_std | best_test_auroc_mean | best_test_auroc_std | best_val_q8_auroc_mean | best_val_q8_auroc_std | best_test_q9_auroc_mean | best_test_q9_auroc_std | delta_best_test_vs_joined_gbdt_mean | delta_best_test_vs_shuffle_mean_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q-holdout | a2 | true_labels | 0.000300 | 3 | 3 | 20260307,20260308,20260309 | 0.863367 | 0.011933 | 0.863791 | 0.012097 | 0.867074 | 0.014924 | 0.866863 | 0.014830 | 0.863791 | 0.012097 | 0.866863 | 0.014830 | 0.153367 | 0.320667 |

## Runs

| run_dir | status | split_mode | ablation | label_mode | seed | shuffle_train_labels_seed | lr | final_epoch | train_pairs | val_pairs | test_pairs | final_train_auroc | final_val_auroc | final_test_auroc | final_val_q8_auroc | final_test_q8_auroc | final_test_q9_auroc | best_epoch | best_val_auroc | best_test_auroc | best_val_q8_auroc | best_test_q8_auroc | best_test_q9_auroc | delta_best_test_vs_joined_gbdt | delta_best_test_vs_shuffle_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_cuda/20260414T200015Z_q-holdout_a2_seed20260307 | completed | q-holdout | a2 | true_labels | 20260307 | -1 | 0.000300 | 50 | 10666 | 2667 | 2667 | 0.886542 | 0.869368 | 0.877112 | 0.869368 |  | 0.877112 | 36 | 0.870204 | 0.876559 | 0.870204 |  | 0.876559 | 0.163063 | 0.330364 |
| artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_cuda/20260414T200306Z_q-holdout_a2_seed20260308 | completed | q-holdout | a2 | true_labels | 20260308 | -1 | 0.000300 | 50 | 10666 | 2667 | 2667 | 0.877968 | 0.849624 | 0.849924 | 0.849624 |  | 0.849924 | 44 | 0.849838 | 0.849791 | 0.849838 |  | 0.849791 | 0.136296 | 0.303596 |
| artifacts/v0_q4_q9_jax_merged/model_runs_q_holdout_cuda/20260414T200559Z_q-holdout_a2_seed20260309 | completed | q-holdout | a2 | true_labels | 20260309 | -1 | 0.000300 | 50 | 10666 | 2667 | 2667 | 0.888984 | 0.871108 | 0.874185 | 0.871108 |  | 0.874185 | 39 | 0.871331 | 0.874238 | 0.871331 |  | 0.874238 | 0.160742 | 0.328043 |
