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
        "--artifact-root", type=str, default="artifacts/v0_exp2_ranking"
    )
    parser.add_argument("--global-seed", type=int, default=20260307)
    parser.add_argument(
        "--include-qubit-8", action="store_true", help="Enable qubit-8 for generation"
    )
    parser.add_argument(
        "--pair-mode",
        choices=["legacy_mix", "matched_budget"],
        default="legacy_mix",
        help="Pair builder strategy",
    )
    parser.add_argument(
        "--matched-gate-tolerance",
        type=int,
        default=0,
        help="Allowed gate-count delta for matched-budget pairs",
    )
    parser.add_argument(
        "--matched-two-qubit-tolerance",
        type=int,
        default=0,
        help="Allowed two-qubit-count delta for matched-budget pairs",
    )
    parser.add_argument(
        "--matched-depth-tolerance",
        type=int,
        default=1,
        help="Allowed depth delta for matched-budget pairs",
    )
    parser.add_argument(
        "--matched-exact-budget-ratio",
        type=float,
        default=0.50,
        help="Quota ratio for exact-budget matched pairs",
    )
    parser.add_argument(
        "--matched-mutation-ratio",
        type=float,
        default=0.30,
        help="Quota ratio for mutation-derived pairs",
    )
    parser.add_argument(
        "--matched-random-ratio",
        type=float,
        default=0.20,
        help="Quota ratio for random pairs in matched-budget mode",
    )
    parser.add_argument(
        "--mutation-attempts-per-anchor",
        type=int,
        default=8,
        help="Mutation attempts to try per anchor circuit",
    )
    parser.add_argument(
        "--enable-experimental-cz-shift",
        action="store_true",
        help="Enable the experimental CZ temporal shift mutation operator",
    )
    parser.add_argument(
        "--allow-mutation-of-mutation",
        action="store_true",
        help="Allow mutation circuits to be used as mutation anchors",
    )
    parser.add_argument(
        "--disable-hard-near-budget-depth-only",
        action="store_true",
        help="Disable the depth-only near-budget fallback policy",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> V0Config:
    if args.config_json:
        cfg = V0Config.from_json(args.config_json)
    else:
        cfg = V0Config()

    cfg.artifact_root = args.artifact_root
    cfg.global_seed = int(args.global_seed)
    if args.include_qubit_8:
        cfg.include_qubit_8 = True
    cfg.pair_mode = str(args.pair_mode)
    cfg.matched_gate_tolerance = int(args.matched_gate_tolerance)
    cfg.matched_two_qubit_tolerance = int(args.matched_two_qubit_tolerance)
    cfg.matched_depth_tolerance = int(args.matched_depth_tolerance)
    cfg.matched_exact_budget_ratio = float(args.matched_exact_budget_ratio)
    cfg.matched_mutation_ratio = float(args.matched_mutation_ratio)
    cfg.matched_random_ratio = float(args.matched_random_ratio)
    cfg.mutation_attempts_per_anchor = int(args.mutation_attempts_per_anchor)
    cfg.enable_experimental_cz_shift = bool(args.enable_experimental_cz_shift)
    cfg.allow_mutation_of_mutation = bool(args.allow_mutation_of_mutation)
    cfg.hard_near_budget_depth_only = not bool(
        args.disable_hard_near_budget_depth_only
    )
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
    elif args.command == "validate":
        circuits, pairs = load_both(cfg)
        validate_schema(circuits, pairs)
        print("Schema validation passed.")
    elif args.command == "run-all":
        run_all(cfg)
    else:
        raise ValueError(f"Unknown command: {args.command}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
