from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


ARTIFACT_ROOT = ROOT / "artifacts" / "v0_q4_q9_jax_merged"
OUT_DIR = ARTIFACT_ROOT / "presentation_figures"

BLUE = "#2563eb"
BLUE_LIGHT = "#93c5fd"
BLUE_PALE = "#dbeafe"
GREEN = "#16a34a"
ORANGE = "#f97316"
RED = "#dc2626"
SLATE = "#475569"
SLATE_DARK = "#111827"
GRID = "#e5e7eb"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _set_style()
    _plot_expressibility_concept()
    _plot_dataset_pipeline()
    _plot_dataset_splits()
    _plot_rlc_dag_schematic()
    _plot_ablation_sweep()
    _plot_main_result()
    _plot_q_holdout_result()
    _write_index()
    print(f"Wrote presentation figures to {OUT_DIR}")
    return 0


def _set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 15,
            "axes.titlesize": 24,
            "axes.labelsize": 17,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": SLATE_DARK,
            "axes.labelcolor": SLATE_DARK,
            "xtick.color": SLATE_DARK,
            "ytick.color": SLATE_DARK,
        }
    )


def _new_slide() -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    return fig, ax


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}", offset: float = 0.012) -> None:
    for bar in bars:
        height = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
            color=SLATE_DARK,
        )


def _plot_expressibility_concept() -> None:
    fig, ax = _new_slide()
    f = np.linspace(0, 1, 600)
    dim = 64
    haar = (dim - 1) * np.power(1 - f, dim - 2)
    restricted = 16 * np.exp(-((f - 0.22) ** 2) / 0.008) + 3 * np.exp(
        -((f - 0.55) ** 2) / 0.025
    )
    restricted /= np.trapezoid(restricted, f)
    haar = haar / haar.max()
    restricted = restricted / restricted.max()

    ax.plot(f, haar, color=SLATE, linewidth=3, label="Haar reference")
    ax.plot(f, restricted, color=BLUE, linewidth=3, label="sampled circuit ensemble")
    ax.fill_between(f, haar, color=SLATE, alpha=0.08)
    ax.fill_between(f, restricted, color=BLUE, alpha=0.12)
    ax.set_xlim(0, 0.75)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Pairwise state fidelity  F = |<psi|phi>|^2")
    ax.set_ylabel("Relative density")
    ax.set_title("Expressibility: Conceptual Fidelity-Distribution Comparison", fontweight="bold")
    ax.text(
        0.37,
        0.72,
        "Random parameters induce an ensemble of output states.\n"
        "Expressibility is estimated from how its fidelity distribution\n"
        "differs from the Haar reference.",
        transform=ax.transAxes,
        fontsize=16,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor=GRID),
    )
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.02,
        0.05,
        "Shape comparison, normalized for presentation",
        transform=ax.transAxes,
        fontsize=12,
        color=SLATE,
    )
    ax.grid(axis="y", color=GRID)
    _save(fig, "01_expressibility_concept")


def _plot_dataset_pipeline() -> None:
    fig, ax = _new_slide()
    ax.axis("off")
    ax.set_title("Dataset Construction Is Part of the Contribution", fontweight="bold", pad=18)

    steps = [
        ("Random U3/CZ\ncircuits", "controlled q4-q9 budgets"),
        ("Expressibility\nestimation", "sampled state behavior"),
        ("Pairwise ranking\nby margin", "which circuit is more expressive?"),
        ("Accepted pairs", "uncertain comparisons filtered"),
        ("Leakage audit\n+ RLC-DAG", "baselines before graph claims"),
    ]
    xs = np.linspace(0.1, 0.9, len(steps))
    y = 0.58
    for idx, ((title, subtitle), x) in enumerate(zip(steps, xs)):
        _box(ax, x - 0.085, y - 0.12, 0.17, 0.24, BLUE_PALE, BLUE)
        ax.text(x, y + 0.035, title, ha="center", va="center", fontsize=16, fontweight="bold")
        ax.text(x, y - 0.075, subtitle, ha="center", va="center", fontsize=12, color=SLATE)
        if idx < len(steps) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 0.095, y),
                    (xs[idx + 1] - 0.095, y),
                    transform=ax.transAxes,
                    arrowstyle="-|>",
                    mutation_scale=18,
                    linewidth=2,
                    color=SLATE_DARK,
                )
            )
    ax.text(
        0.5,
        0.18,
        "Final target: accepted pairwise rankings, not raw noisy scalar regression.",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color=SLATE_DARK,
        transform=ax.transAxes,
    )
    _save(fig, "02_dataset_pipeline")


def _plot_dataset_splits() -> None:
    pairs = pd.read_parquet(ARTIFACT_ROOT / "ranking_pairs.parquet")
    accepted = pairs[pairs["status"] == "accepted"].copy()
    pair_counts = accepted.groupby(["split", "num_qubits"]).size().unstack(fill_value=0)

    holdout = accepted.copy()
    q = holdout["num_qubits"].astype(int)
    holdout.loc[q.isin([4, 5, 6, 7]), "split"] = "train"
    holdout.loc[q == 8, "split"] = "val"
    holdout.loc[q == 9, "split"] = "test"
    holdout_counts = holdout.groupby(["split", "num_qubits"]).size().unstack(fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
    _stacked_split_axis(axes[0], pair_counts, "Existing Pair Split")
    _stacked_split_axis(axes[1], holdout_counts, "Q-Holdout Split")
    axes[0].set_ylabel("Accepted ranking pairs")
    fig.suptitle("Same Artifact, Two Evaluation Protocols", fontsize=24, fontweight="bold")
    _save(fig, "03_dataset_splits")


def _stacked_split_axis(ax: plt.Axes, counts: pd.DataFrame, title: str) -> None:
    splits = ["train", "val", "test"]
    qubits = [4, 5, 6, 7, 8, 9]
    palette = ["#bfdbfe", "#93c5fd", "#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8"]
    bottom = np.zeros(len(splits))
    for idx, q in enumerate(qubits):
        vals = np.array([counts[q].get(split, 0) if q in counts else 0 for split in splits])
        ax.bar(splits, vals, bottom=bottom, color=palette[idx], label=f"q{q}", width=0.62)
        bottom += vals
    for x, total in enumerate(bottom):
        ax.text(x, total + 160, f"{int(total)}", ha="center", fontsize=13, fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.legend(ncol=3, frameon=False, loc="upper right")


def _plot_rlc_dag_schematic() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5))
    circuit_ax, graph_ax = axes
    for ax in axes:
        ax.axis("off")
    fig.suptitle("RLC-DAG: From Circuit Operations to Causal Dependencies", fontsize=24, fontweight="bold")

    ys = [0.75, 0.52, 0.29]
    for idx, y in enumerate(ys):
        circuit_ax.plot([0.06, 0.96], [y, y], color=SLATE_DARK, linewidth=2)
        circuit_ax.text(0.02, y, f"q{idx}", va="center", ha="right", fontsize=16, fontweight="bold")
    gates = [
        (0.18, 0, "U3"),
        (0.30, 1, "U3"),
        (0.42, (0, 1), "CZ"),
        (0.58, 1, "U3"),
        (0.72, (1, 2), "CZ"),
        (0.86, 2, "U3"),
    ]
    for x, target, label in gates:
        if isinstance(target, tuple):
            y1, y2 = ys[target[0]], ys[target[1]]
            circuit_ax.plot([x, x], [y1, y2], color=BLUE, linewidth=4)
            circuit_ax.scatter([x, x], [y1, y2], s=340, color=BLUE, zorder=3)
            circuit_ax.text(
                x,
                (y1 + y2) / 2,
                label,
                ha="center",
                va="center",
                color="white",
                fontsize=12,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=BLUE, edgecolor=BLUE),
                zorder=4,
            )
        else:
            circuit_ax.text(
                x,
                ys[target],
                label,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.33", facecolor=BLUE_PALE, edgecolor=BLUE, linewidth=2),
            )
    circuit_ax.set_title("Quantum circuit", fontweight="bold")

    nodes = {
        "U3 q0": (0.16, 0.75),
        "U3 q1": (0.16, 0.52),
        "CZ 0-1": (0.43, 0.64),
        "U3 q1'": (0.62, 0.52),
        "CZ 1-2": (0.78, 0.40),
        "U3 q2": (0.92, 0.29),
    }
    edges = [
        ("U3 q0", "CZ 0-1"),
        ("U3 q1", "CZ 0-1"),
        ("CZ 0-1", "U3 q1'"),
        ("U3 q1'", "CZ 1-2"),
        ("CZ 1-2", "U3 q2"),
    ]
    for src, dst in edges:
        graph_ax.annotate(
            "",
            xy=nodes[dst],
            xytext=nodes[src],
            arrowprops=dict(arrowstyle="-|>", color=SLATE_DARK, linewidth=2.2, mutation_scale=18),
        )
    for label, (x, y) in nodes.items():
        is_cz = label.startswith("CZ")
        graph_ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color="white" if is_cz else SLATE_DARK,
            fontsize=12,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.36",
                facecolor=BLUE if is_cz else BLUE_PALE,
                edgecolor=BLUE,
                linewidth=2,
            ),
        )
    graph_ax.text(
        0.5,
        0.08,
        "Nodes are gates. Edges follow shared-qubit causal order.",
        ha="center",
        fontsize=15,
        fontweight="bold",
        transform=graph_ax.transAxes,
    )
    graph_ax.set_title("Gate DAG", fontweight="bold")
    _save(fig, "04_rlc_dag_schematic")


def _plot_ablation_sweep() -> None:
    labels = ["A0\none-hot\n+ SPD", "A1\n+ degree", "A2\n+ lightcone", "A3\n+ merge", "A4\n+ CZ distance"]
    values = [0.7865, 0.8032, 0.8594, 0.8569, 0.8305]
    colors = [BLUE_LIGHT, BLUE_LIGHT, BLUE, BLUE_LIGHT, BLUE_LIGHT]

    fig, ax = _new_slide()
    bars = ax.bar(labels, values, color=colors, width=0.64)
    _annotate_bars(ax, bars)
    ax.axhline(0.7135, color=SLATE, linestyle="--", linewidth=2.2, label="joined scalar GBDT: 0.7135")
    ax.set_ylim(0.45, 0.93)
    ax.set_ylabel("Test AUROC")
    ax.set_title("Ablation: Lightcone Count Gives the Major Lift", fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "05_ablation_sweep")


def _plot_main_result() -> None:
    labels = ["No learning", "Shuffled\nlabels", "Pair-delta\nGBDT", "Joined scalar\nGBDT", "RLC-DAG\nA2"]
    values = [0.4928, 0.5462, 0.5926, 0.7135, 0.8604]
    errors = [0.0, 0.0454, 0.0, 0.0, 0.0035]
    colors = [ORANGE, ORANGE, SLATE, SLATE, BLUE]

    fig, ax = _new_slide()
    bars = ax.bar(labels, values, yerr=errors, capsize=6, color=colors, width=0.64)
    _annotate_bars(ax, bars)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("Test AUROC")
    ax.set_title("Model 1.1: Graph Topology Beats Scalar Leakage", fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.text(
        3.5,
        0.79,
        "+0.1469 over\njoined scalar",
        ha="center",
        fontsize=15,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.85),
    )
    _save(fig, "06_main_result")


def _plot_q_holdout_result() -> None:
    labels = [
        "No learning",
        "Pair-delta\nGBDT",
        "Joined scalar\nGBDT",
        "A2 shuffled\nlabels",
        "A0 true\nlabels",
        "A2 true\nlabels",
    ]
    values = [0.5306, 0.5556, 0.6678, 0.6807, 0.7577, 0.8669]
    errors = [0.0, 0.0, 0.0, 0.0522, 0.0666, 0.0148]
    colors = [ORANGE, SLATE, SLATE, ORANGE, BLUE_LIGHT, BLUE]

    fig, ax = _new_slide()
    bars = ax.bar(labels, values, yerr=errors, capsize=6, color=colors, width=0.64)
    _annotate_bars(ax, bars)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("q9 Test AUROC")
    ax.set_title("Q-Holdout: Train q4-q7, Validate q8, Test q9", fontweight="bold")
    ax.grid(axis="y", color=GRID)
    ax.text(
        4.2,
        0.81,
        "A2 holds under\nupward q extrapolation",
        ha="center",
        fontsize=15,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.85),
    )
    _save(fig, "07_q_holdout_result")


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, face: str, edge: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.025",
            linewidth=2,
            edgecolor=edge,
            facecolor=face,
            transform=ax.transAxes,
        )
    )


def _write_index() -> None:
    files = [
        ("01_expressibility_concept", "Quantum expressibility concept"),
        ("02_dataset_pipeline", "Dataset construction pipeline"),
        ("03_dataset_splits", "Dataset split counts"),
        ("04_rlc_dag_schematic", "Circuit to RLC-DAG schematic"),
        ("05_ablation_sweep", "Ablation sweep"),
        ("06_main_result", "Main mixed-split result"),
        ("07_q_holdout_result", "Q-holdout result"),
    ]
    payload = {
        "artifact_root": str(ARTIFACT_ROOT.relative_to(ROOT)),
        "figures": [
            {
                "name": name,
                "description": desc,
                "png": str((OUT_DIR / f"{name}.png").relative_to(ROOT)),
                "svg": str((OUT_DIR / f"{name}.svg").relative_to(ROOT)),
            }
            for name, desc in files
        ],
    }
    (OUT_DIR / "figure_index.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = ["# Presentation Figures", ""]
    for name, desc in files:
        lines.extend(
            [
                f"## {desc}",
                "",
                f"- PNG: `{(OUT_DIR / f'{name}.png').relative_to(ROOT)}`",
                f"- SVG: `{(OUT_DIR / f'{name}.svg').relative_to(ROOT)}`",
                "",
            ]
        )
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
