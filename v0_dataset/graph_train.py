from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from v0_dataset.graph_cache import artifact_file_stats, load_or_build_graph_cache
from v0_dataset.graph_data import (
    ABLATIONS,
    GraphRecord,
    UNREACHABLE_SPD_BUCKET,
    feature_names_for_ablation,
    feature_schema,
    feature_schema_hash,
)
from v0_dataset.graph_metrics import metrics_by_split_and_q
from v0_dataset.graph_models import SiameseGraphRanker
from v0_dataset.io import ensure_dir, read_parquet
from v0_dataset.splits import apply_ranking_pair_split_mode


SCALAR_BASELINES = {
    "pair_gbdt_test_auroc": 0.5925731966053749,
    "joined_gbdt_test_auroc": 0.713495756718529,
}


@dataclass(frozen=True)
class GraphTrainingConfig:
    artifact_root: str = "artifacts/v0_q4_q9_jax_merged"
    run_root: str = ""
    run_dir: str = ""
    resume: str = "none"
    ablation: str = "a0"
    device: str = "auto"
    epochs: int = 50
    batch_size: int = 256
    hidden_dim: int = 128
    layers: int = 3
    heads: int = 4
    dropout: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 20260307
    amp: bool = False
    num_workers: int = 0
    eval_batch_size: int = 512
    shuffle_train_labels_seed: int = -1
    split_mode: str = "pair"


class PairGraphDataset(Dataset):
    def __init__(self, pairs: pd.DataFrame, graphs: dict[str, GraphRecord]) -> None:
        self.rows = pairs[
            ["circuit_i_id", "circuit_j_id", "label", "split", "num_qubits"]
        ].to_dict("records")
        self.graphs = graphs

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[int(idx)]
        return {
            "left": self.graphs[str(row["circuit_i_id"])],
            "right": self.graphs[str(row["circuit_j_id"])],
            "label": float(row["label"]),
            "split": str(row["split"]),
            "num_qubits": int(row["num_qubits"]),
        }


def run_graph_training(cfg: GraphTrainingConfig) -> dict[str, Any]:
    if cfg.ablation not in ABLATIONS:
        raise ValueError(f"Unsupported ablation {cfg.ablation!r}")
    _set_seed(cfg.seed)

    artifact_root = Path(cfg.artifact_root)
    run_dir = _resolve_run_dir(cfg)
    ensure_dir(run_dir)
    ensure_dir(run_dir / "checkpoints")
    manifest_path = run_dir / "run_manifest.json"
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.jsonl"

    manifest = _initial_manifest(cfg, run_dir)
    _atomic_json(manifest, manifest_path)
    _atomic_json(asdict(cfg), config_path)

    try:
        circuits, pairs = _load_and_validate_artifact(artifact_root)
        accepted_pairs = pairs[pairs["status"] == "accepted"].copy()
        accepted_pairs = _apply_split_mode(accepted_pairs, cfg.split_mode)
        if int(cfg.shuffle_train_labels_seed) >= 0:
            accepted_pairs = _shuffle_train_labels(
                accepted_pairs, int(cfg.shuffle_train_labels_seed)
            )
        graphs = load_or_build_graph_cache(
            artifact_root=artifact_root,
            cache_dir=run_dir / "graph_cache",
            ablation=cfg.ablation,
            circuits=circuits,
        )
        _validate_graph_refs(accepted_pairs, graphs)

        device = _resolve_device(cfg.device)
        input_dim = len(feature_names_for_ablation(cfg.ablation))
        model_cfg = _model_config(cfg, input_dim)
        model = SiameseGraphRanker(**model_cfg).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(cfg.epochs))
        )
        amp_enabled = bool(cfg.amp and device.type == "cuda")
        scaler = _make_grad_scaler(amp_enabled)
        criterion = nn.BCEWithLogitsLoss()

        start_epoch = 1
        global_step = 0
        best_val_auroc = -float("inf")
        resume_path = _resolve_resume_path(cfg, run_dir)
        if resume_path is not None:
            checkpoint = _torch_load_checkpoint(resume_path, device)
            _validate_checkpoint(checkpoint, cfg, model_cfg, artifact_root)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            scaler.load_state_dict(checkpoint["amp_scaler_state_dict"])
            _restore_rng_state(checkpoint.get("rng_state", {}), device)
            start_epoch = int(checkpoint["epoch"]) + 1
            global_step = int(checkpoint["global_step"])
            best_val_auroc = float(checkpoint.get("best_val_auroc", best_val_auroc))

        train_df = accepted_pairs[accepted_pairs["split"] == "train"].copy()
        split_frames = {
            split: accepted_pairs[accepted_pairs["split"] == split].copy()
            for split in ["train", "val", "test"]
        }
        train_loader = _make_loader(
            train_df, graphs, cfg.batch_size, shuffle=True, cfg=cfg
        )
        eval_loaders = {
            split: _make_loader(frame, graphs, cfg.eval_batch_size, shuffle=False, cfg=cfg)
            for split, frame in split_frames.items()
            if not frame.empty
        }

        _update_manifest(
            manifest_path,
            {
                "status": "running",
                "dataset": _dataset_summary(circuits, pairs, accepted_pairs),
                "device": _device_summary(device),
                "feature_schema": feature_schema(cfg.ablation),
                "feature_schema_hash": feature_schema_hash(cfg.ablation),
                "scalar_baselines": SCALAR_BASELINES,
                "started_training_at": _utc_now(),
            },
        )

        last_metrics: dict[str, Any] = {}
        for epoch in range(start_epoch, int(cfg.epochs) + 1):
            epoch_start = time.time()
            train_loss, global_step = _train_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                scaler=scaler,
                amp_enabled=amp_enabled,
                device=device,
                global_step=global_step,
            )
            scheduler.step()
            eval_metrics = _evaluate_all(model, eval_loaders, split_frames, device)
            val_auroc = eval_metrics["by_split"].get("val", {}).get("auroc")
            improved = val_auroc is not None and float(val_auroc) > best_val_auroc
            if improved:
                best_val_auroc = float(val_auroc)

            last_metrics = {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "train_loss": float(train_loss),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": float(time.time() - epoch_start),
                **eval_metrics,
                "best_val_auroc": best_val_auroc,
            }
            _append_jsonl(metrics_path, last_metrics)
            checkpoint_payload = _checkpoint_payload(
                cfg=cfg,
                model_cfg=model_cfg,
                artifact_root=artifact_root,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                best_val_auroc=best_val_auroc,
                metrics=last_metrics,
            )
            _atomic_torch_save(checkpoint_payload, run_dir / "checkpoints" / "last.pt")
            if improved:
                _atomic_torch_save(
                    checkpoint_payload,
                    run_dir / "checkpoints" / "best_val_auroc.pt",
                )

        _update_manifest(
            manifest_path,
            {
                "status": "completed",
                "completed_at": _utc_now(),
                "last_metrics": last_metrics,
            },
        )
        return {"run_dir": str(run_dir), "metrics": last_metrics}
    except Exception as exc:
        _update_manifest(
            manifest_path,
            {
                "status": "failed",
                "failed_at": _utc_now(),
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            },
        )
        raise


def _make_loader(
    pairs: pd.DataFrame,
    graphs: dict[str, GraphRecord],
    batch_size: int,
    *,
    shuffle: bool,
    cfg: GraphTrainingConfig,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(cfg.seed))
    return DataLoader(
        PairGraphDataset(pairs, graphs),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(cfg.num_workers),
        collate_fn=collate_pair_graphs,
        generator=generator if shuffle else None,
    )


def collate_pair_graphs(items: list[dict[str, Any]]) -> dict[str, Any]:
    left = _collate_graphs([item["left"] for item in items])
    right = _collate_graphs([item["right"] for item in items])
    return {
        "left": left,
        "right": right,
        "label": torch.tensor([item["label"] for item in items], dtype=torch.float32),
        "split": [item["split"] for item in items],
        "num_qubits": [item["num_qubits"] for item in items],
    }


def _collate_graphs(graphs: list[GraphRecord]) -> dict[str, torch.Tensor]:
    batch = len(graphs)
    max_nodes = max(int(graph.x.shape[0]) for graph in graphs)
    feature_dim = int(graphs[0].x.shape[1])
    x = torch.zeros((batch, max_nodes, feature_dim), dtype=torch.float32)
    spd = torch.full(
        (batch, max_nodes, max_nodes), UNREACHABLE_SPD_BUCKET, dtype=torch.long
    )
    mask = torch.zeros((batch, max_nodes), dtype=torch.bool)
    for idx, graph in enumerate(graphs):
        nodes = int(graph.x.shape[0])
        x[idx, :nodes] = torch.from_numpy(graph.x)
        spd[idx, :nodes, :nodes] = torch.from_numpy(graph.spd.astype(np.int64))
        mask[idx, :nodes] = True
    return {"x": x, "spd": spd, "mask": mask}


def _train_epoch(
    *,
    model: SiameseGraphRanker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: Any,
    amp_enabled: bool,
    device: torch.device,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    losses: list[float] = []
    for batch in loader:
        left = _batch_to_device(batch["left"], device)
        right = _batch_to_device(batch["right"], device)
        label = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(amp_enabled):
            logits = model(left, right)
            loss = criterion(logits, label)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss: {float(loss.detach().cpu())}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
        global_step += 1
    return float(np.mean(losses)) if losses else float("nan"), global_step


@torch.no_grad()
def _evaluate_all(
    model: SiameseGraphRanker,
    loaders: dict[str, DataLoader],
    split_frames: dict[str, pd.DataFrame],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    frames: list[pd.DataFrame] = []
    probs: list[np.ndarray] = []
    for split, loader in loaders.items():
        split_probs: list[np.ndarray] = []
        for batch in loader:
            logits = model(
                _batch_to_device(batch["left"], device),
                _batch_to_device(batch["right"], device),
            )
            split_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        if split_probs:
            frames.append(split_frames[split])
            probs.append(np.concatenate(split_probs))
    all_frame = pd.concat(frames, ignore_index=True)
    all_probs = np.concatenate(probs)
    by_split, by_split_q = metrics_by_split_and_q(all_frame, all_probs)
    return {"by_split": by_split, "by_split_q": by_split_q}


def _batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _load_and_validate_artifact(artifact_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    circuits = read_parquet(artifact_root / "circuits.parquet")
    pairs = read_parquet(artifact_root / "ranking_pairs.parquet")
    for name in ["equivalence_pairs.parquet", "gold_subset.parquet"]:
        read_parquet(artifact_root / name)
    _validate_pairs(circuits, pairs)
    return circuits, pairs


def _validate_pairs(circuits: pd.DataFrame, pairs: pd.DataFrame) -> None:
    required_c = {"circuit_id", "split", "num_qubits", "gate_list_json"}
    required_p = {
        "pair_id",
        "split",
        "num_qubits",
        "circuit_i_id",
        "circuit_j_id",
        "label",
        "estimated_margin",
        "status",
    }
    missing_c = sorted(required_c - set(circuits.columns))
    missing_p = sorted(required_p - set(pairs.columns))
    if missing_c:
        raise RuntimeError(f"circuits.parquet missing required columns: {missing_c}")
    if missing_p:
        raise RuntimeError(f"ranking_pairs.parquet missing required columns: {missing_p}")
    accepted = pairs[pairs["status"] == "accepted"].copy()
    if accepted.empty:
        raise RuntimeError("No accepted ranking pairs")
    if set(accepted["label"].astype(int).unique()) - {0, 1}:
        raise RuntimeError("Accepted ranking labels must be binary 0/1")
    if accepted[accepted["label"].astype(int) == 1]["estimated_margin"].le(0).any():
        raise RuntimeError("label=1 pair has non-positive estimated_margin")
    if accepted[accepted["label"].astype(int) == 0]["estimated_margin"].ge(0).any():
        raise RuntimeError("label=0 pair has non-negative estimated_margin")
    split_set = set(accepted["split"].astype(str).unique())
    if not {"train", "val", "test"}.issubset(split_set):
        raise RuntimeError(f"Accepted pairs missing required splits: {sorted(split_set)}")
    if accepted[accepted["split"] == "train"]["label"].nunique() < 2:
        raise RuntimeError("Train split has only one accepted label class")

    circuit_meta = circuits.set_index("circuit_id")[["split", "num_qubits"]].to_dict("index")
    for row in accepted.to_dict("records"):
        left = circuit_meta.get(row["circuit_i_id"])
        right = circuit_meta.get(row["circuit_j_id"])
        if left is None or right is None:
            raise RuntimeError(f"Pair {row['pair_id']} references a missing circuit")
        if str(row["split"]) != str(left["split"]) or str(row["split"]) != str(right["split"]):
            raise RuntimeError(f"Pair {row['pair_id']} crosses split boundaries")
        if int(row["num_qubits"]) != int(left["num_qubits"]) or int(row["num_qubits"]) != int(right["num_qubits"]):
            raise RuntimeError(f"Pair {row['pair_id']} crosses qubit buckets")

    for split in ["val", "test"]:
        qs = set(accepted[accepted["split"] == split]["num_qubits"].astype(int).unique())
        if not {8, 9}.issubset(qs):
            raise RuntimeError(f"{split} accepted pairs missing q8/q9 buckets: {sorted(qs)}")


def _validate_graph_refs(pairs: pd.DataFrame, graphs: dict[str, GraphRecord]) -> None:
    ids = set(pairs["circuit_i_id"].astype(str)) | set(pairs["circuit_j_id"].astype(str))
    missing = sorted(ids - set(graphs))
    if missing:
        raise RuntimeError(f"Missing graph records for {len(missing)} circuits")
    for circuit_id in ids:
        graph = graphs[circuit_id]
        if not np.isfinite(graph.x).all():
            raise RuntimeError(f"Graph {circuit_id} contains non-finite features")


def _dataset_summary(
    circuits: pd.DataFrame, pairs: pd.DataFrame, accepted: pd.DataFrame
) -> dict[str, Any]:
    return {
        "row_counts": {
            "circuits.parquet": int(len(circuits)),
            "ranking_pairs.parquet": int(len(pairs)),
            "accepted_ranking_pairs": int(len(accepted)),
        },
        "accepted_by_split": {
            str(k): int(v) for k, v in accepted["split"].value_counts().sort_index().items()
        },
        "accepted_by_split_q": {
            f"{split}_q{int(q)}": int(v)
            for (split, q), v in accepted.groupby(["split", "num_qubits"]).size().items()
        },
    }


def _initial_manifest(cfg: GraphTrainingConfig, run_dir: Path) -> dict[str, Any]:
    artifact_root = Path(cfg.artifact_root)
    return {
        "status": "running",
        "created_at": _utc_now(),
        "run_dir": str(run_dir),
        "config": asdict(cfg),
        "artifact_root": str(artifact_root),
        "artifact_file_stats": artifact_file_stats(artifact_root),
        "environment": _environment_summary(),
    }


def _environment_summary() -> dict[str, Any]:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_vram_gb": round(float(props.total_memory) / float(1024**3), 3),
            }
        )
    return info


def _device_summary(device: torch.device) -> dict[str, Any]:
    return {"device": str(device), **_environment_summary()}


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _resolve_run_dir(cfg: GraphTrainingConfig) -> Path:
    if cfg.run_dir:
        return Path(cfg.run_dir)
    root = Path(cfg.run_root) if cfg.run_root else Path(cfg.artifact_root) / "model_runs"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return root / f"{stamp}_{cfg.split_mode}_{cfg.ablation}_seed{cfg.seed}"


def _resolve_resume_path(cfg: GraphTrainingConfig, run_dir: Path) -> Path | None:
    if cfg.resume == "none":
        return None
    if cfg.resume == "auto":
        path = run_dir / "checkpoints" / "last.pt"
    else:
        path = Path(cfg.resume)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def _model_config(cfg: GraphTrainingConfig, input_dim: int) -> dict[str, Any]:
    return {
        "input_dim": int(input_dim),
        "hidden_dim": int(cfg.hidden_dim),
        "layers": int(cfg.layers),
        "heads": int(cfg.heads),
        "dropout": float(cfg.dropout),
    }


def _checkpoint_payload(
    *,
    cfg: GraphTrainingConfig,
    model_cfg: dict[str, Any],
    artifact_root: Path,
    model: SiameseGraphRanker,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Any,
    epoch: int,
    global_step: int,
    best_val_auroc: float,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_auroc": float(best_val_auroc),
        "config": asdict(cfg),
        "model_config": model_cfg,
        "feature_schema": feature_schema(cfg.ablation),
        "feature_schema_hash": feature_schema_hash(cfg.ablation),
        "artifact_file_stats": artifact_file_stats(artifact_root),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "amp_scaler_state_dict": scaler.state_dict(),
        "rng_state": _rng_state(),
        "metrics": metrics,
    }


def _validate_checkpoint(
    checkpoint: dict[str, Any],
    cfg: GraphTrainingConfig,
    model_cfg: dict[str, Any],
    artifact_root: Path,
) -> None:
    if checkpoint.get("model_config") != model_cfg:
        raise RuntimeError("Checkpoint model_config does not match requested config")
    if checkpoint.get("feature_schema_hash") != feature_schema_hash(cfg.ablation):
        raise RuntimeError("Checkpoint feature schema does not match requested ablation")
    if checkpoint.get("artifact_file_stats") != artifact_file_stats(artifact_root):
        raise RuntimeError("Checkpoint artifact file stats do not match current dataset")
    old = dict(checkpoint.get("config", {}))
    new = asdict(cfg)
    old.setdefault("shuffle_train_labels_seed", -1)
    old.setdefault("split_mode", "pair")
    ignored = {"resume", "run_dir", "run_root", "epochs"}
    for key in ignored:
        old.pop(key, None)
        new.pop(key, None)
    if old != new:
        raise RuntimeError("Checkpoint config does not match requested config")


def _shuffle_train_labels(pairs: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = pairs.copy()
    rng = np.random.default_rng(int(seed))
    train_mask = out["split"].astype(str) == "train"
    for num_qubits in sorted(out.loc[train_mask, "num_qubits"].astype(int).unique()):
        idx = out.index[train_mask & (out["num_qubits"].astype(int) == int(num_qubits))]
        labels = out.loc[idx, "label"].to_numpy(dtype=int).copy()
        rng.shuffle(labels)
        out.loc[idx, "label"] = labels
    return out


def _apply_split_mode(pairs: pd.DataFrame, split_mode: str) -> pd.DataFrame:
    return apply_ranking_pair_split_mode(pairs, split_mode)


def _make_grad_scaler(amp_enabled: bool) -> Any:
    if hasattr(torch, "amp"):
        return torch.amp.GradScaler("cuda", enabled=amp_enabled)
    return torch.cuda.amp.GradScaler(enabled=amp_enabled)


def _autocast(amp_enabled: bool) -> Any:
    if hasattr(torch, "amp"):
        return torch.amp.autocast("cuda", enabled=amp_enabled)
    return torch.cuda.amp.autocast(enabled=amp_enabled)


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")


def _update_manifest(path: Path, patch: dict[str, Any]) -> None:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    payload.update(patch)
    _atomic_json(payload, path)


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    tmp.replace(path)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    tmp.replace(path)


def _torch_load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
