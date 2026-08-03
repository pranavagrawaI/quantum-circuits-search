from __future__ import annotations

import json
import pickle
import tempfile
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from v0_dataset.graph_data import (
    GraphRecord,
    build_graphs_from_circuits,
    feature_schema,
    feature_schema_hash,
)
from v0_dataset.io import ensure_dir, read_parquet


def artifact_file_stats(artifact_root: Path) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for name in [
        "circuits.parquet",
        "ranking_pairs.parquet",
        "equivalence_pairs.parquet",
        "gold_subset.parquet",
    ]:
        path = artifact_root / name
        st = path.stat()
        stats[name] = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    return stats


def load_or_build_graph_cache(
    *,
    artifact_root: Path,
    cache_dir: Path,
    ablation: str,
    circuits: pd.DataFrame | None = None,
) -> dict[str, GraphRecord]:
    ensure_dir(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    graphs_path = cache_dir / "graphs.pkl"
    if circuits is None:
        circuits = read_parquet(artifact_root / "circuits.parquet")
    expected = {
        "artifact_root": str(artifact_root),
        "artifact_file_stats": artifact_file_stats(artifact_root),
        "circuit_frame_signature": _circuit_frame_signature(circuits),
        "feature_schema": feature_schema(ablation),
        "feature_schema_hash": feature_schema_hash(ablation),
        "cache_format": "pickle_graph_record_v1",
    }
    if manifest_path.exists() and graphs_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            actual = json.load(f)
        if actual == expected:
            with open(graphs_path, "rb") as f:
                return pickle.load(f)

    graphs = build_graphs_from_circuits(circuits, ablation)
    _atomic_pickle(graphs, graphs_path)
    _atomic_json(expected, manifest_path)
    return graphs


def _circuit_frame_signature(circuits: pd.DataFrame) -> dict[str, Any]:
    ids = sorted(str(value) for value in circuits["circuit_id"].tolist())
    digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    return {"count": int(len(circuits)), "circuit_id_hash": digest}


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        tmp = Path(f.name)
    tmp.replace(path)


def _atomic_pickle(payload: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        tmp = Path(f.name)
    tmp.replace(path)
