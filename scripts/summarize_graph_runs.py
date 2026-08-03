from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


RUN_FIELDS = [
    "run_dir",
    "status",
    "split_mode",
    "ablation",
    "label_mode",
    "seed",
    "shuffle_train_labels_seed",
    "lr",
    "final_epoch",
    "train_pairs",
    "val_pairs",
    "test_pairs",
    "final_train_auroc",
    "final_val_auroc",
    "final_test_auroc",
    "final_val_q8_auroc",
    "final_test_q8_auroc",
    "final_test_q9_auroc",
    "best_epoch",
    "best_val_auroc",
    "best_test_auroc",
    "best_val_q8_auroc",
    "best_test_q8_auroc",
    "best_test_q9_auroc",
    "delta_best_test_vs_joined_gbdt",
    "delta_best_test_vs_shuffle_mean",
]

AGGREGATE_FIELDS = [
    "split_mode",
    "ablation",
    "label_mode",
    "lr",
    "runs",
    "completed_runs",
    "seeds",
    "final_val_auroc_mean",
    "final_val_auroc_std",
    "best_val_auroc_mean",
    "best_val_auroc_std",
    "final_test_auroc_mean",
    "final_test_auroc_std",
    "best_test_auroc_mean",
    "best_test_auroc_std",
    "best_val_q8_auroc_mean",
    "best_val_q8_auroc_std",
    "best_test_q9_auroc_mean",
    "best_test_q9_auroc_std",
    "delta_best_test_vs_joined_gbdt_mean",
    "delta_best_test_vs_shuffle_mean_mean",
]

JOINED_GBDT_TEST_AUROC = 0.713495756718529
SHUFFLE_A0_TEST_AUROC_MEAN = 0.5461953323703818


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize graph ranker run folders.")
    parser.add_argument("run_roots", nargs="+", help="Run root directories to scan.")
    parser.add_argument("--output-csv", default="", help="Optional per-run CSV output path.")
    parser.add_argument("--output-md", default="", help="Optional Markdown output path.")
    parser.add_argument(
        "--aggregate-csv", default="", help="Optional aggregate CSV output path."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = []
    for root in args.run_roots:
        rows.extend(_scan_run_root(Path(root)))
    rows = sorted(rows, key=lambda r: r["run_dir"])
    aggregates = _aggregate_rows(rows)

    if args.output_csv:
        _write_csv(Path(args.output_csv), rows, RUN_FIELDS)
    if args.aggregate_csv:
        _write_csv(Path(args.aggregate_csv), aggregates, AGGREGATE_FIELDS)
    if args.output_md:
        _write_text(Path(args.output_md), _to_markdown(rows, aggregates))
    if not args.output_csv and not args.aggregate_csv and not args.output_md:
        print(_to_markdown(rows, aggregates))
    return 0


def _scan_run_root(root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for manifest_path in sorted(root.glob("*/run_manifest.json")):
        run_dir = manifest_path.parent
        try:
            out.append(_summarize_run(run_dir))
        except Exception as exc:
            out.append({"run_dir": str(run_dir), "status": f"summary_error:{type(exc).__name__}"})
    return out


def _summarize_run(run_dir: Path) -> dict[str, Any]:
    manifest = _read_json(run_dir / "run_manifest.json")
    config = _read_json(run_dir / "config.json")
    history = _read_metrics_history(run_dir / "metrics.jsonl")
    final = history[-1] if history else {}
    best = _best_metrics_from_history(history)
    if not best:
        best = _read_best_checkpoint_metrics(run_dir / "checkpoints" / "best_val_auroc.pt")
    shuffle_seed = config.get("shuffle_train_labels_seed", -1)
    label_mode = "shuffled_train_labels" if int(shuffle_seed) >= 0 else "true_labels"

    row = {
        "run_dir": str(run_dir),
        "status": manifest.get("status", ""),
        "split_mode": config.get("split_mode", "pair"),
        "ablation": config.get("ablation", ""),
        "label_mode": label_mode,
        "seed": config.get("seed", ""),
        "shuffle_train_labels_seed": shuffle_seed,
        "lr": config.get("lr", ""),
        "final_epoch": final.get("epoch", ""),
        "train_pairs": _split_metric(final, "train", "pairs"),
        "val_pairs": _split_metric(final, "val", "pairs"),
        "test_pairs": _split_metric(final, "test", "pairs"),
        "final_train_auroc": _split_metric(final, "train", "auroc"),
        "final_val_auroc": _split_metric(final, "val", "auroc"),
        "final_test_auroc": _split_metric(final, "test", "auroc"),
        "final_val_q8_auroc": _split_q_metric(final, "val", "q8", "auroc"),
        "final_test_q8_auroc": _split_q_metric(final, "test", "q8", "auroc"),
        "final_test_q9_auroc": _split_q_metric(final, "test", "q9", "auroc"),
        "best_epoch": best.get("epoch", ""),
        "best_val_auroc": _split_metric(best, "val", "auroc"),
        "best_test_auroc": _split_metric(best, "test", "auroc"),
        "best_val_q8_auroc": _split_q_metric(best, "val", "q8", "auroc"),
        "best_test_q8_auroc": _split_q_metric(best, "test", "q8", "auroc"),
        "best_test_q9_auroc": _split_q_metric(best, "test", "q9", "auroc"),
    }
    best_test = row["best_test_auroc"]
    row["delta_best_test_vs_joined_gbdt"] = (
        float(best_test) - JOINED_GBDT_TEST_AUROC if best_test != "" else ""
    )
    row["delta_best_test_vs_shuffle_mean"] = (
        float(best_test) - SHUFFLE_A0_TEST_AUROC_MEAN if best_test != "" else ""
    )
    return row


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_metrics_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def _best_metrics_from_history(history: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        metrics
        for metrics in history
        if _split_metric(metrics, "val", "auroc") not in ("", None)
    ]
    if not candidates:
        return {}
    return max(candidates, key=lambda metrics: float(_split_metric(metrics, "val", "auroc")))


def _read_best_checkpoint_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        import torch
    except ModuleNotFoundError:
        return {}
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    return dict(payload.get("metrics", {}))


def _split_metric(metrics: dict[str, Any], split: str, metric: str) -> Any:
    return metrics.get("by_split", {}).get(split, {}).get(metric, "")


def _split_q_metric(metrics: dict[str, Any], split: str, q: str, metric: str) -> Any:
    return metrics.get("by_split_q", {}).get(split, {}).get(q, {}).get(metric, "")


def _aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("split_mode", ""),
            row.get("ablation", ""),
            row.get("label_mode", ""),
            row.get("lr", ""),
        )
        grouped[key].append(row)

    aggregates: list[dict[str, Any]] = []
    metric_names = [
        "final_val_auroc",
        "best_val_auroc",
        "final_test_auroc",
        "best_test_auroc",
        "best_val_q8_auroc",
        "best_test_q9_auroc",
    ]
    for key, group in sorted(grouped.items()):
        split_mode, ablation, label_mode, lr = key
        aggregate = {
            "split_mode": split_mode,
            "ablation": ablation,
            "label_mode": label_mode,
            "lr": lr,
            "runs": len(group),
            "completed_runs": sum(1 for row in group if row.get("status") == "completed"),
            "seeds": ",".join(sorted({str(row.get("seed", "")) for row in group})),
        }
        for metric in metric_names:
            values = _numeric_values(row.get(metric, "") for row in group)
            aggregate[f"{metric}_mean"] = statistics.mean(values) if values else ""
            aggregate[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0 if values else ""
        best_test_values = _numeric_values(row.get("best_test_auroc", "") for row in group)
        aggregate["delta_best_test_vs_joined_gbdt_mean"] = (
            statistics.mean(best_test_values) - JOINED_GBDT_TEST_AUROC
            if best_test_values
            else ""
        )
        aggregate["delta_best_test_vs_shuffle_mean_mean"] = (
            statistics.mean(best_test_values) - SHUFFLE_A0_TEST_AUROC_MEAN
            if best_test_values
            else ""
        )
        aggregates.append(aggregate)
    return aggregates


def _numeric_values(values: Any) -> list[float]:
    out: list[float] = []
    for value in values:
        if value in ("", None):
            continue
        out.append(float(value))
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_cell(row.get(field, "")) for field in fields})


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _to_markdown(rows: list[dict[str, Any]], aggregates: list[dict[str, Any]]) -> str:
    parts = []
    if aggregates:
        parts.append("## Aggregates\n\n" + _markdown_table(aggregates, AGGREGATE_FIELDS))
    parts.append("## Runs\n\n" + _markdown_table(rows, RUN_FIELDS))
    return "\n".join(parts)


def _markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    sep = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = [
        "| " + " | ".join(_format_cell(row.get(field, "")) for field in fields) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body]) + "\n"


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
