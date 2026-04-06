from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    try:
        df.to_parquet(p, index=False)
    except Exception as exc:
        raise RuntimeError(
            "Failed to write parquet. Install a parquet engine like pyarrow or fastparquet."
        ) from exc


def read_parquet(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet file not found: {p}")
    try:
        return pd.read_parquet(p)
    except Exception as exc:
        raise RuntimeError(
            "Failed to read parquet. Install a parquet engine like pyarrow or fastparquet."
        ) from exc


def load_manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Manifest is corrupt: {p}. Remove it or choose a fresh artifact_root."
        ) from exc


def save_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_suffix(f"{p.suffix}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.flush()
    tmp.replace(p)


def update_manifest(path: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    manifest = load_manifest(path)
    _merge_dict(manifest, payload)
    save_manifest(path, manifest)
    return manifest


def _merge_dict(target: dict[str, Any], src: dict[str, Any]) -> None:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_dict(target[key], value)
        else:
            target[key] = value
