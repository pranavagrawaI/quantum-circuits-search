from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repo root is importable when this script is executed directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v0_dataset.config import V0Config
from v0_dataset.pipeline import (
    initialize_manifest,
    load_both,
    run_all,
    run_baseline,
    run_build_pairs,
    run_estimate_exp2,
    run_generate_circuits,
    run_gold_audit,
    run_re_audit,
    run_split,
    validate_schema,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build V0 pairwise Exp2 ranking dataset"
    )
    parser.add_argument(
        "command",
        choices=[
            "init",
            "generate-circuits",
            "estimate-exp2",
            "split",
            "build-pairs",
            "gold-audit",
            "baseline",
            "re-audit",
            "validate",
            "run-all",
        ],
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--config-json",
        type=str,
        default="",
        help="Optional JSON file for V0Config overrides",
    )
    parser.add_argument(
        "--artifact-root", type=str, default=""
    )
    parser.add_argument("--global-seed", type=int, default=None)
    parser.add_argument(
        "--include-qubit-8", action="store_true", help="Enable qubit-8 for generation"
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> V0Config:
    if args.config_json:
        cfg = V0Config.from_json(args.config_json)
    else:
        cfg = V0Config()

    if args.artifact_root:
        cfg.artifact_root = str(args.artifact_root)
    if args.global_seed is not None:
        cfg.global_seed = int(args.global_seed)
    if args.include_qubit_8:
        cfg.include_qubit_8 = True
    return cfg


def main() -> int:
    args = parse_args()
    cfg = build_config(args)

    if args.command == "init":
        initialize_manifest(cfg)
    elif args.command == "generate-circuits":
        initialize_manifest(cfg)
        run_generate_circuits(cfg)
    elif args.command == "estimate-exp2":
        initialize_manifest(cfg)
        run_estimate_exp2(cfg)
    elif args.command == "split":
        initialize_manifest(cfg)
        run_split(cfg)
    elif args.command == "build-pairs":
        initialize_manifest(cfg)
        run_build_pairs(cfg)
    elif args.command == "gold-audit":
        initialize_manifest(cfg)
        run_gold_audit(cfg)
    elif args.command == "baseline":
        initialize_manifest(cfg)
        run_baseline(cfg)
    elif args.command == "re-audit":
        initialize_manifest(cfg)
        run_re_audit(cfg)
    elif args.command == "validate":
        circuits, ranking_pairs, equivalence_pairs = load_both(cfg)
        validate_schema(circuits, ranking_pairs, equivalence_pairs)
        print("Schema validation passed.")
    elif args.command == "run-all":
        run_all(cfg)
    else:
        raise ValueError(f"Unknown command: {args.command}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
