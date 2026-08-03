from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train pure-PyTorch RLC-DAG Graphormer ranker."
    )
    parser.add_argument("--artifact-root", default="artifacts/v0_q4_q9_jax_merged")
    parser.add_argument("--run-root", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument(
        "--resume",
        default="none",
        help="none, auto, or path to a checkpoint. auto uses <run-dir>/checkpoints/last.pt.",
    )
    parser.add_argument("--ablation", choices=["a0", "a1", "a2", "a3", "a4"], default="a0")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260307)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument(
        "--split-mode",
        choices=["pair", "q-holdout"],
        default="pair",
        help="pair uses ranking_pairs split; q-holdout trains q4-q7, validates q8, tests q9.",
    )
    parser.add_argument(
        "--shuffle-train-labels-seed",
        type=int,
        default=-1,
        help="Debug control: shuffle train labels within q buckets when >= 0.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from v0_dataset.graph_train import GraphTrainingConfig, run_graph_training
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise SystemExit(
                "PyTorch is not installed in this environment. Install a CUDA PyTorch "
                "wheel for the RTX 5060 before running graph training."
            ) from exc
        raise

    cfg = GraphTrainingConfig(**vars(args))
    result = run_graph_training(cfg)
    print(json.dumps({"config": asdict(cfg), **result}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
