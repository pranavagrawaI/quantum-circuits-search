from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Ensure repo root is importable when this script is executed directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v0_dataset.io import ensure_dir, load_manifest, read_parquet, save_manifest, write_parquet
from v0_dataset.pipeline import validate_schema


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge multiple V0 dataset shard artifact directories"
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=str,
        help="Destination artifact directory for merged outputs",
    )
    parser.add_argument(
        "artifact_roots",
        nargs="+",
        help="Shard artifact directories to merge",
    )
    return parser.parse_args()


def _required_path(root: Path, name: str) -> Path:
    path = root / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required shard artifact: {path}")
    return path


def _read_optional_parquet(path: Path) -> pd.DataFrame | None:
    return read_parquet(path) if path.exists() else None


def _concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def merge_artifact_roots(
    artifact_roots: list[str | Path], output_root: str | Path
) -> dict[str, Any]:
    roots = [Path(root).resolve() for root in artifact_roots]
    if len(roots) < 2:
        raise ValueError("Need at least two shard artifact directories to merge")
    if len(set(roots)) != len(roots):
        raise ValueError("Shard artifact directories must be distinct")

    out_root = Path(output_root).resolve()
    if out_root in roots:
        raise ValueError("output_root must not be one of the shard artifact directories")
    ensure_dir(out_root)

    circuits_frames: list[pd.DataFrame] = []
    ranking_frames: list[pd.DataFrame] = []
    equivalence_frames: list[pd.DataFrame] = []
    gold_frames: list[pd.DataFrame] = []
    shard_summaries: list[dict[str, Any]] = []

    any_gold = False
    all_gold = True
    for root in roots:
        manifest = load_manifest(_required_path(root, "manifest.json"))
        circuits = read_parquet(_required_path(root, "circuits.parquet"))
        ranking_pairs = read_parquet(_required_path(root, "ranking_pairs.parquet"))
        equivalence_pairs = read_parquet(_required_path(root, "equivalence_pairs.parquet"))
        gold_df = _read_optional_parquet(root / "gold_subset.parquet")
        any_gold = any_gold or (gold_df is not None)
        all_gold = all_gold and (gold_df is not None)

        circuits_frames.append(circuits)
        ranking_frames.append(ranking_pairs)
        equivalence_frames.append(equivalence_pairs)
        if gold_df is not None:
            gold_frames.append(gold_df)

        shard_summaries.append(
            {
                "artifact_root": str(root),
                "config": manifest.get("config"),
                "stages": sorted(manifest.get("stages", {}).keys()),
                "circuits_total": int(len(circuits)),
                "ranking_pairs_total": int(len(ranking_pairs)),
                "equivalence_pairs_total": int(len(equivalence_pairs)),
                "gold_subset_size": int(len(gold_df)) if gold_df is not None else None,
            }
        )

    if any_gold and not all_gold:
        raise RuntimeError(
            "gold_subset.parquet must be present in either all shards or none of them"
        )

    circuits_merged = _concat_frames(circuits_frames).sort_values(
        ["num_qubits", "split", "circuit_id"]
    ).reset_index(drop=True)
    ranking_merged = _concat_frames(ranking_frames).sort_values(
        ["num_qubits", "split", "pair_id"]
    ).reset_index(drop=True)
    equivalence_merged = _concat_frames(equivalence_frames).sort_values(
        ["num_qubits", "split", "pair_id"]
    ).reset_index(drop=True)

    validate_schema(circuits_merged, ranking_merged, equivalence_merged)

    write_parquet(circuits_merged, out_root / "circuits.parquet")
    write_parquet(ranking_merged, out_root / "ranking_pairs.parquet")
    write_parquet(equivalence_merged, out_root / "equivalence_pairs.parquet")

    gold_subset_size = 0
    if gold_frames:
        gold_merged = _concat_frames(gold_frames).sort_values(
            ["num_qubits", "split", "circuit_id"]
        ).reset_index(drop=True)
        write_parquet(gold_merged, out_root / "gold_subset.parquet")
        gold_subset_size = int(len(gold_merged))

    manifest = {
        "created_at": _utc_now(),
        "merged_from": shard_summaries,
        "stages": {
            "merge-shards": {
                "completed_at": _utc_now(),
                "source_artifact_roots": [str(root) for root in roots],
                "circuits_total": int(len(circuits_merged)),
                "ranking_pairs_total": int(len(ranking_merged)),
                "equivalence_pairs_total": int(len(equivalence_merged)),
                "gold_subset_size": gold_subset_size,
            }
        },
    }
    save_manifest(out_root / "manifest.json", manifest)
    return manifest["stages"]["merge-shards"]


def main() -> int:
    args = _parse_args()
    summary = merge_artifact_roots(
        artifact_roots=[Path(root) for root in args.artifact_roots],
        output_root=Path(args.output_root),
    )
    print(
        "Merged shards: "
        f"circuits={summary['circuits_total']} "
        f"ranking_pairs={summary['ranking_pairs_total']} "
        f"equivalence_pairs={summary['equivalence_pairs_total']} "
        f"gold_subset={summary['gold_subset_size']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
