from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.lines as lines
import matplotlib.patches as patches
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "v0_q4_q9_jax_merged" / "presentation_figures_final"

INK = "#111827"
MUTED = "#64748b"
LIGHT = "#e5e7eb"
BLUE = "#2563eb"
BLUE_LIGHT = "#bfdbfe"
ORANGE = "#f97316"
GREEN = "#16a34a"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    _fig_01_expressibility_intuition()
    _fig_02_cost_explosion()
    _fig_03_pairwise_supervision()
    _fig_04_dataset_pipeline()
    _fig_05_dag_representation()
    _fig_06_main_result()
    _fig_07_controls()
    _fig_08_q_holdout()
    _fig_09_lightcone()
    _write_index()
    print(f"Wrote final presentation figures to {OUT_DIR}")
    return 0


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 18,
            "axes.titlesize": 26,
            "axes.labelsize": 19,
            "xtick.labelsize": 17,
            "ytick.labelsize": 17,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )


def _slide() -> tuple[plt.Figure, plt.Axes]:
    return plt.subplots(figsize=(13.33, 7.5))


def _save(fig: plt.Figure, name: str, *, use_tight_layout: bool = True) -> None:
    if use_tight_layout:
        fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def _box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    *,
    face: str = "white",
    edge: str = INK,
    color: str = INK,
    size: int = 18,
    weight: str = "bold",
) -> None:
    x, y = xy
    w, h = wh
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
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight=weight,
        color=color,
        transform=ax.transAxes,
    )


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=22,
            linewidth=2.2,
            color=INK,
        )
    )


def _annotate_bars(ax: plt.Axes, bars, offset: float = 0.012, errors: list[float] | None = None) -> None:
    for i, bar in enumerate(bars):
        h = float(bar.get_height())
        err = errors[i] if errors is not None else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + err + offset,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=17,
            fontweight="bold",
            color=INK,
        )


def _fig_01_expressibility_intuition() -> None:
    rng = np.random.default_rng(42)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), dpi=300)
    fig.suptitle(
        "Expressibility: How Broadly Can the Circuit Explore State Space?",
        fontsize=16,
        fontweight="bold",
        y=1.05,
    )

    def draw_circle(ax: plt.Axes) -> None:
        circle = Circle((0, 0), 1, color="#1f2937", fill=False, linewidth=2)
        ax.add_patch(circle)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.axis("off")

    draw_circle(ax1)
    ax1.set_title("Low expressibility", fontsize=14, fontweight="bold", pad=15)
    x_low = rng.normal(0.25, 0.12, 45)
    y_low = rng.normal(0.15, 0.12, 45)
    ax1.scatter(
        x_low,
        y_low,
        color="#3b82f6",
        s=60,
        alpha=0.85,
        edgecolors="white",
        linewidth=0.5,
    )
    ax1.text(0, -1.25, "States occupy a narrow region", ha="center", fontsize=12, color="#6b7280")

    draw_circle(ax2)
    ax2.set_title("High expressibility", fontsize=14, fontweight="bold", pad=15)
    r = np.sqrt(rng.uniform(0, 0.95**2, 65))
    theta = rng.uniform(0, 2 * np.pi, 65)
    x_high = r * np.cos(theta)
    y_high = r * np.sin(theta)
    ax2.scatter(
        x_high,
        y_high,
        color="#3b82f6",
        s=60,
        alpha=0.85,
        edgecolors="white",
        linewidth=0.5,
    )
    ax2.text(0, -1.25, "States spread broadly", ha="center", fontsize=12, color="#6b7280")
    _save(fig, "01_expressibility_intuition")


def _fig_02_cost_explosion() -> None:
    fig, ax = _slide()
    q = np.arange(4, 13)
    dim = 2**q
    ax.plot(
        q,
        dim,
        color="#ef4444",
        linewidth=3,
        marker="o",
        markersize=8,
        markerfacecolor="white",
        markeredgewidth=2,
        zorder=3,
    )
    ax.fill_between(q, dim, color="#ef4444", alpha=0.1, zorder=2)
    ax.set_title(
        "State Dimension Grows Exponentially",
        fontsize=18,
        fontweight="bold",
        pad=20,
        color="#111827",
    )
    ax.set_xlabel("Qubits (q)", fontsize=14, fontweight="medium", color="#374151")
    ax.set_ylabel("State Dimension ($2^q$)", fontsize=14, fontweight="medium", color="#374151")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")
    ax.tick_params(axis="both", colors="#4b5563", labelsize=12)
    ax.yaxis.grid(True, linestyle="--", color="#e5e7eb", alpha=0.7, zorder=1)
    ax.set_xticks(q)
    bbox_props = dict(boxstyle="round,pad=0.6", fc="white", ec="#d1d5db", lw=1.5, alpha=0.95)
    ax.annotate(
        "Expressibility estimation needs many\nsampled states in this vast space.",
        xy=(8, 2**8),
        xycoords="data",
        xytext=(6.5, 2500),
        textcoords="data",
        fontsize=13,
        fontweight="bold",
        color="#1f2937",
        bbox=bbox_props,
        arrowprops=dict(arrowstyle="->", color="#9ca3af", lw=1.5, connectionstyle="arc3,rad=0.1"),
        zorder=4,
    )
    _save(fig, "02_cost_explosion")


def _fig_03_pairwise_supervision() -> None:
    fig = plt.figure(figsize=(12, 6), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    font_title = {"fontsize": 24, "fontweight": "bold", "color": "#111827"}
    font_subtitle = {"fontsize": 18, "fontweight": "bold", "color": "#374151"}
    font_box = {"fontsize": 14, "color": "#ffffff"}
    font_math = {"fontsize": 16, "fontweight": "medium", "color": "#1f2937"}
    font_order = {"fontsize": 24, "fontweight": "bold", "color": "#3b82f6"}
    font_desc = {"fontsize": 12, "color": "#6b7280", "fontweight": "medium"}

    color_slate = "#6b7280"
    color_blue = "#3b82f6"
    color_amber = "#f59e0b"
    color_separator = "#e5e7eb"

    ax.text(0.5, 0.95, "From Noisy Scores to Reliable Comparisons", ha="center", fontdict=font_title)
    ax.axvline(0.5, color=color_separator, linewidth=2, ymin=0.1, ymax=0.85)

    def draw_panel(
        axis: plt.Axes,
        x: float,
        y: float,
        width: float,
        height: float,
        text: str,
        bgcolor: str,
        text_font: dict[str, str | int] = font_box,
    ) -> None:
        panel = patches.FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.08",
            fc=bgcolor,
            ec="#d1d5db",
            lw=1.5,
            alpha=0.9,
            mutation_aspect=0.8,
        )
        axis.add_patch(panel)
        axis.text(x, y, text, ha="center", va="center", fontdict=text_font)

    draw_panel(ax, 0.25, 0.8, 0.4, 0.08, "Absolute target", color_slate, text_font=font_subtitle)

    panel_w, panel_h = 0.2, 0.06
    cx_a, cy_a = 0.2, 0.6
    draw_panel(ax, cx_a, cy_a, panel_w, panel_h, "Circuit A", color_slate)

    ax.add_line(
        lines.Line2D(
            [cx_a + panel_w / 2, 0.38],
            [cy_a, cy_a],
            lw=2,
            color="#4b5563",
            zorder=3,
            marker=">",
            markevery=(0, 1),
        )
    )

    ebx, eby = 0.44, cy_a
    eb_h = 0.1
    ax.add_line(lines.Line2D([ebx, ebx], [eby - eb_h / 2, eby + eb_h / 2], lw=2.5, color=color_amber))
    ax.add_line(
        lines.Line2D(
            [ebx - 0.015, ebx + 0.015],
            [eby + eb_h / 2, eby + eb_h / 2],
            lw=2.5,
            color=color_amber,
        )
    )
    ax.add_line(
        lines.Line2D(
            [ebx - 0.015, ebx + 0.015],
            [eby - eb_h / 2, eby - eb_h / 2],
            lw=2.5,
            color=color_amber,
        )
    )
    ax.scatter(ebx, eby, color=color_amber, s=150, zorder=4)
    ax.text(ebx, eby - 0.12, r"$\operatorname{Exp}(A) = 0.83 \pm \varepsilon$", ha="center", fontdict=font_math)
    ax.text(0.25, 0.2, "noisy magnitude", ha="center", fontdict=font_desc)

    draw_panel(ax, 0.75, 0.8, 0.4, 0.08, "Pairwise target", color_blue, text_font=font_subtitle)

    panel_w_pw, panel_h_pw = 0.14, 0.06
    cy_pw = cy_a
    cx_pw1 = 0.65
    cx_pw2 = cx_pw1 + panel_w_pw + 0.02
    cx_pw3 = cx_pw2 + panel_w_pw + 0.02

    draw_panel(ax, cx_pw1, cy_pw, panel_w_pw, panel_h_pw, "Circuit A", color_blue)
    draw_panel(ax, cx_pw2, cy_pw, panel_w_pw, panel_h_pw, "Circuit B", color_blue)
    draw_panel(ax, cx_pw3, cy_pw, panel_w_pw, panel_h_pw, "Circuit C", color_blue)

    def draw_conn(x1: float, x2: float, y: float, gap: float) -> None:
        ax.add_line(
            lines.Line2D(
                [x1 + gap / 2, x2 - gap / 2],
                [y, y],
                lw=2,
                color="#9ca3af",
                zorder=3,
                marker=">",
                markevery=(0, 1),
            )
        )

    draw_conn(cx_pw1, cx_pw2, cy_pw, panel_w_pw)
    draw_conn(cx_pw2, cx_pw3, cy_pw, panel_w_pw)
    ax.text(0.75, 0.4, r"$A > B > C$", ha="center", fontdict=font_order)
    ax.text(0.75, 0.2, "confident ordering", ha="center", fontdict=font_desc)
    _save(fig, "03_pairwise_supervision", use_tight_layout=False)


def _fig_04_dataset_pipeline() -> None:
    fig, ax = _slide()
    ax.axis("off")
    ax.set_title("Dataset Pipeline: Circuits to Accepted Ranking Pairs", fontweight="bold", pad=12)

    steps = [
        "Generate\nU3/CZ circuits",
        "Estimate\nexpressibility",
        "Form candidate\npairs",
        "Filter uncertain\ncomparisons",
        "Accepted ranking\ndataset",
    ]
    xs = np.linspace(0.08, 0.92, len(steps))
    box_w = 0.13
    box_h = 0.18
    arrow_pad = 0.075
    for i, (x, step) in enumerate(zip(xs, steps)):
        _box(ax, (x - box_w / 2, 0.52), (box_w, box_h), step, face="#f8fafc" if i < 4 else BLUE_LIGHT, edge=BLUE, size=16)
        if i < len(steps) - 1:
            _arrow(ax, (x + arrow_pad, 0.61), (xs[i + 1] - arrow_pad, 0.61))
    ax.text(
        0.5,
        0.28,
        "37,824 circuits  →  31,824 candidate pairs  →  16,000 accepted pairs",
        ha="center",
        fontsize=23,
        fontweight="bold",
        color=INK,
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.18,
        "Accepted pairs filter out ambiguous comparisons.",
        ha="center",
        fontsize=18,
        color=MUTED,
        transform=ax.transAxes,
    )
    _save(fig, "04_dataset_pipeline")


def _fig_05_dag_representation() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5))
    fig.suptitle("RLC-DAG Representation", fontweight="bold")
    circuit_ax, dag_ax = axes
    for ax in axes:
        ax.axis("off")

    ys = [0.72, 0.50, 0.28]
    for i, y in enumerate(ys):
        circuit_ax.plot([0.08, 0.94], [y, y], color=INK, linewidth=2.5)
        circuit_ax.text(0.03, y, f"q{i}", ha="right", va="center", fontsize=18, fontweight="bold")
    _u3(circuit_ax, 0.20, ys[0])
    _u3(circuit_ax, 0.32, ys[1])
    _cz(circuit_ax, 0.45, ys[0], ys[1], "CZ")
    _u3(circuit_ax, 0.62, ys[1])
    _cz(circuit_ax, 0.77, ys[1], ys[2], "CZ")
    _u3(circuit_ax, 0.90, ys[2])
    circuit_ax.set_title("Circuit", fontweight="bold")

    nodes = {
        "U3 q0": (0.18, 0.72),
        "U3 q1": (0.18, 0.48),
        "CZ 0-1": (0.44, 0.60),
        "U3 q1'": (0.63, 0.48),
        "CZ 1-2": (0.78, 0.35),
        "U3 q2": (0.93, 0.23),
    }
    edges = [("U3 q0", "CZ 0-1"), ("U3 q1", "CZ 0-1"), ("CZ 0-1", "U3 q1'"), ("U3 q1'", "CZ 1-2"), ("CZ 1-2", "U3 q2")]
    for src, dst in edges:
        dag_ax.annotate("", xy=nodes[dst], xytext=nodes[src], arrowprops=dict(arrowstyle="-|>", linewidth=2.2, color=INK, mutation_scale=18))
    for label, (x, y) in nodes.items():
        is_cz = label.startswith("CZ")
        dag_ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="white" if is_cz else INK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BLUE if is_cz else BLUE_LIGHT, edgecolor=BLUE, linewidth=2),
        )
    dag_ax.set_title("DAG: causal flow", fontweight="bold")
    dag_ax.text(0.5, 0.08, "nodes = gates     edges = shared-qubit order", ha="center", fontsize=17, fontweight="bold", transform=dag_ax.transAxes)
    _save(fig, "05_dag_representation")


def _u3(ax: plt.Axes, x: float, y: float) -> None:
    ax.text(x, y, "U3", ha="center", va="center", fontsize=14, fontweight="bold", bbox=dict(boxstyle="round,pad=0.28", facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=2))


def _cz(ax: plt.Axes, x: float, y1: float, y2: float, label: str) -> None:
    ax.plot([x, x], [y1, y2], color=BLUE, linewidth=4)
    ax.scatter([x, x], [y1, y2], s=260, color=BLUE, zorder=3)
    ax.text(x, (y1 + y2) / 2, label, ha="center", va="center", fontsize=13, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.23", facecolor=BLUE, edgecolor=BLUE), zorder=4)


def _fig_06_main_result() -> None:
    fig, ax = _slide()
    labels = ["Pair deltas", "Scalar\nGBDT", "A0\ncausal", "A2\n+ lightcone"]
    values = [0.5926, 0.7135, 0.7865, 0.8604]
    colors = [MUTED, MUTED, MUTED, BLUE]
    bars = ax.bar(labels, values, color=colors, width=0.62)
    _annotate_bars(ax, bars)
    ax.set_ylim(0.5, 0.92)
    ax.set_ylabel("Test AUROC")
    ax.set_title("Main Result: Topology Beats Scalar Summaries", fontweight="bold")
    ax.grid(axis="y", color=LIGHT, linewidth=1)
    _save(fig, "06_main_result")


def _fig_07_controls() -> None:
    fig, ax = _slide()
    labels = ["No learning", "Shuffled\nlabels", "A2"]
    values = [0.4928, 0.5462, 0.8604]
    errors = [0.0, 0.0454, 0.0035]
    colors = [ORANGE, ORANGE, BLUE]
    bars = ax.bar(labels, values, yerr=errors, capsize=7, color=colors, width=0.56)
    _annotate_bars(ax, bars, errors=errors)
    ax.axhline(0.5, color=INK, linewidth=1.8, linestyle="--")
    ax.set_ylim(0.4, 0.92)
    ax.set_ylabel("Test AUROC")
    ax.set_title("Controls: Not Initialization or Label Leakage", fontweight="bold")
    ax.grid(axis="y", color=LIGHT, linewidth=1)
    _save(fig, "07_controls")


def _fig_08_q_holdout() -> None:
    fig, ax = _slide()
    labels = ["Scalar\nGBDT", "A0", "A2"]
    values = [0.6678, 0.7577, 0.8669]
    errors = [0.0, 0.0666, 0.0148]
    colors = [MUTED, MUTED, BLUE]
    bars = ax.bar(labels, values, yerr=errors, capsize=7, color=colors, width=0.58)
    _annotate_bars(ax, bars, errors=errors)
    ax.set_ylim(0.55, 0.92)
    ax.set_ylabel("q9 Test AUROC")
    ax.set_title("Q-Holdout: Train q4-q7 → Test q9", fontweight="bold")
    ax.grid(axis="y", color=LIGHT, linewidth=1)
    _save(fig, "08_q_holdout")


def _fig_09_lightcone() -> None:
    fig, ax = _slide()
    ax.axis("off")
    ax.set_title("Lightcone Intuition: Local Propagation Around a Gate", fontweight="bold", pad=12)
    nodes = {
        "a": (0.16, 0.63),
        "b": (0.30, 0.72),
        "c": (0.30, 0.48),
        "root": (0.48, 0.60),
        "e": (0.64, 0.72),
        "f": (0.64, 0.48),
        "g": (0.80, 0.60),
        "h": (0.90, 0.42),
    }
    edges = [("a", "b"), ("a", "c"), ("b", "root"), ("c", "root"), ("root", "e"), ("root", "f"), ("e", "g"), ("f", "g"), ("g", "h")]
    highlighted = {"b", "c", "root", "e", "f", "g"}
    for src, dst in edges:
        color = BLUE if src in highlighted and dst in highlighted else LIGHT
        ax.annotate("", xy=nodes[dst], xytext=nodes[src], arrowprops=dict(arrowstyle="-|>", linewidth=2.4, color=color, mutation_scale=17), xycoords=ax.transAxes)
    for name, (x, y) in nodes.items():
        is_root = name == "root"
        in_lc = name in highlighted
        face = BLUE if is_root else BLUE_LIGHT if in_lc else "white"
        edge = BLUE if in_lc else MUTED
        text = "gate" if not is_root else "chosen\ngate"
        ax.text(x, y, text, ha="center", va="center", fontsize=15, fontweight="bold", color="white" if is_root else INK, bbox=dict(boxstyle="round,pad=0.32", facecolor=face, edgecolor=edge, linewidth=2), transform=ax.transAxes)
    ax.text(0.5, 0.24, "A2 adds the number of qubits touched inside a 3-hop local lightcone.", ha="center", fontsize=20, fontweight="bold", transform=ax.transAxes)
    _save(fig, "09_lightcone_intuition")


def _write_index() -> None:
    names = [
        ("01_expressibility_intuition", "Low vs high expressibility intuition"),
        ("02_cost_explosion", "State-dimension cost explosion"),
        ("03_pairwise_supervision", "Absolute vs pairwise supervision"),
        ("04_dataset_pipeline", "Dataset construction pipeline"),
        ("05_dag_representation", "Circuit to DAG representation"),
        ("06_main_result", "Main result chart"),
        ("07_controls", "Controls chart"),
        ("08_q_holdout", "Q-holdout chart"),
        ("09_lightcone_intuition", "Optional lightcone intuition"),
    ]
    index = {
        "figures": [
            {
                "name": name,
                "description": desc,
                "png": str((OUT_DIR / f"{name}.png").relative_to(ROOT)),
                "svg": str((OUT_DIR / f"{name}.svg").relative_to(ROOT)),
            }
            for name, desc in names
        ]
    }
    (OUT_DIR / "figure_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    readme = ["# Final Presentation Figures", ""]
    for name, desc in names:
        readme.extend(
            [
                f"## {desc}",
                f"- PNG: `{(OUT_DIR / f'{name}.png').relative_to(ROOT)}`",
                f"- SVG: `{(OUT_DIR / f'{name}.svg').relative_to(ROOT)}`",
                "",
            ]
        )
    (OUT_DIR / "README.md").write_text("\n".join(readme), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
