"""Draw Supplementary Fig. S1 from the CSV files in plot_data."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "plot_data"
OUT = ROOT / "code" / "output"

DYNAMICS = ["Kuramoto", "SIS", "Gene", "FHN", "HR", "Rossler"]
DYN_COLORS = {
    "Kuramoto": "#6A9EC0",
    "SIS": "#065EA8",
    "Gene": "#9CBECC",
    "FHN": "#6850A4",
    "HR": "#9C76B2",
    "Rossler": "#B689BA",
}
DYN_MARKERS = {"Kuramoto": "o", "SIS": "s", "Gene": "D", "FHN": "^", "HR": "v", "Rossler": "P"}
DYN_STYLES = {
    "Kuramoto": "-",
    "SIS": "--",
    "Gene": "-.",
    "FHN": ":",
    "HR": (0, (4, 1.5)),
    "Rossler": (0, (1.2, 1.2)),
}
METHODS = ["Ours", "Two-Step", "LAGNA"]
METHOD_DISPLAY = {"Ours": "SIGN", "Two-Step": "Two-Step", "LAGNA": "LaGNA"}
METHOD_COLORS = {"Ours": "#2D7AB4", "Two-Step": "#C55FA2", "LAGNA": "#54229A"}
METHOD_MARKERS = {"Ours": "o", "Two-Step": "s", "LAGNA": "^"}
TEXT = "#1C1C1C"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.6,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.0,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.6,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", pad=1.0)
    ax.xaxis.labelpad = 0.5
    ax.yaxis.labelpad = 2.5
    ax.xaxis.label.set_horizontalalignment("center")
    ax.yaxis.label.set_verticalalignment("center")


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dynamics_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0], color=DYN_COLORS[d], lw=1.0, linestyle=DYN_STYLES[d],
            marker=DYN_MARKERS[d], markersize=2.6, markerfacecolor="white",
            markeredgewidth=0.55, label=d,
        )
        for d in DYNAMICS
    ]


def panel_label(ax: plt.Axes, label: str) -> None:
    text_fn = getattr(ax, "text2D", ax.text)
    text_fn(-0.16, 1.04, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.4, fontweight="bold", color=TEXT)


def plot_dynamics(ax: plt.Axes, frame: pd.DataFrame, *, xlim: tuple[float, float], ylim: tuple[float, float],
                  xlabel: str | None = None, ylabel: str | None = None) -> None:
    for dynamics in DYNAMICS:
        sub = frame[frame["dynamics"] == dynamics].sort_values("x")
        if sub.empty:
            continue
        x = sub["x"].to_numpy(float)
        y = sub["mean"].to_numpy(float)
        s = sub["std"].to_numpy(float)
        ax.fill_between(x, np.maximum(y - s, 0), y + s, color=DYN_COLORS[dynamics], alpha=0.15, linewidth=0)
        ax.plot(x, y, color=DYN_COLORS[dynamics], lw=0.85, linestyle=DYN_STYLES[dynamics],
                marker=DYN_MARKERS[dynamics], markersize=2.1, markerfacecolor="white",
                markeredgewidth=0.45)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    style_axis(ax)


def joint_limits(frames: list[pd.DataFrame], *, xpad: float = 0.04, ypad: float = 0.06) -> tuple[tuple[float, float], tuple[float, float]]:
    x_values = np.concatenate([f["x"].to_numpy(float) for f in frames])
    y_values = np.concatenate([(f["mean"] + f["std"]).to_numpy(float) for f in frames])
    x_values = x_values[np.isfinite(x_values)]
    y_values = y_values[np.isfinite(y_values)]
    xmin, xmax = float(np.min(x_values)), float(np.max(x_values))
    span = max(xmax - xmin, abs(xmax), 1e-6)
    xlim = (xmin - xpad * span, xmax + xpad * span)
    if xmin >= 0:
        xlim = (max(0.0, xlim[0]), xlim[1])
    ymax = max(float(np.max(y_values)) * (1 + ypad), 1e-6)
    return xlim, (0.0, ymax)


def plot_coupling(ax: plt.Axes, frame: pd.DataFrame, *, xlim: tuple[float, float], ylim: tuple[float, float],
                  xlabel: str | None, ylabel: str | None, show_right_label: bool) -> None:
    plot_dynamics(ax, frame, xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
    sub = frame[frame["dynamics"] == "FHN"].sort_values("x")
    if "sync" not in sub or sub.empty:
        return
    right = ax.twinx()
    right.plot(sub["x"], sub["sync"], color="#654EA3", lw=0.8, linestyle="--", alpha=0.8)
    right.set_ylim(0.4, 1.0)
    right.set_yticks([0.4, 0.7, 1.0])
    if show_right_label:
        right.set_ylabel(r"$\langle R\rangle$", labelpad=1.5)
    else:
        right.set_yticklabels([])
    right.tick_params(direction="out", pad=0.8, labelsize=5.0, width=0.4, length=1.8)
    # ``axes.spines.right`` is disabled globally for the main plots.  A
    # twinned axis inherits that setting, so explicitly re-enable the right
    # spine here for both Coupling panels.
    right.spines["right"].set_visible(True)
    right.spines["right"].set_color(mpl.rcParams["axes.edgecolor"])
    right.spines["right"].set_linewidth(mpl.rcParams["axes.linewidth"])
    right.spines["top"].set_visible(False)


def main() -> None:
    out = OUT / "FigS1_scale_robustness"
    specs = [
        ("Noise", "noise_1k.csv", "noise_100k.csv", "SNR (dB)"),
        ("Sample #", "sampling_points_1k.csv", "sampling_points_100k.csv", "Sampling points (n)"),
        ("Δt", "sampling_interval_1k.csv", "sampling_interval_100k.csv", "Sampling interval (Δt)"),
        ("Heterogeneity", "heterogeneity_1k.csv", "heterogeneity_100k.csv", "σ"),
        ("Coupling", "coupling_1k.csv", "coupling_100k.csv", "Coupling (E)"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(10.8, 4.25), squeeze=False)

    for col, (title, top_name, bottom_name, xlabel) in enumerate(specs):
        top = read_csv(top_name)
        bottom = read_csv(bottom_name)
        xlim, ylim = joint_limits([top, bottom])
        if title not in {"Sample #", "Δt"}:
            ylim = (0.0, 1.0)
        for row, frame in enumerate((top, bottom)):
            ax = axes[row, col]
            panel_label(ax, chr(ord("a") + row * 5 + col))
            if row == 0:
                ax.set_title(title, fontsize=7.2, pad=4)
            show_x = row == 1
            show_y = col == 0
            if title == "Coupling":
                plot_coupling(ax, frame, xlim=xlim, ylim=ylim, xlabel=xlabel if show_x else None,
                              ylabel="sMAPE" if show_y else None, show_right_label=True)
            else:
                plot_dynamics(ax, frame, xlim=xlim, ylim=ylim, xlabel=xlabel if show_x else None,
                              ylabel="sMAPE" if show_y else None)


    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.84, wspace=0.28, hspace=0.34)
    fig.text(0.018, 0.645, "N=1k", rotation=90, rotation_mode="anchor", ha="center", va="center", fontsize=7.0)
    fig.text(0.018, 0.315, "N=100k", rotation=90, rotation_mode="anchor", ha="center", va="center", fontsize=7.0)
    fig.legend(handles=dynamics_handles(), loc="upper center", bbox_to_anchor=(0.53, 0.985), ncol=6,
               fontsize=5.4, handlelength=1.6, columnspacing=0.9, borderaxespad=0.0)
    save_figure(fig, out / "FigS1_scale_robustness")
    for idx, (title, top_name, bottom_name, xlabel) in enumerate(specs):
        fig_p, ax = plt.subplots(figsize=(2.25, 1.75))
        frames = [read_csv(top_name), read_csv(bottom_name)]
        xlim, ylim = joint_limits(frames)
        if title not in {"Sample #", "Δt"}:
            ylim = (0.0, 1.0)
        frame = frames[0]
        if title == "Coupling":
            plot_coupling(ax, frame, xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel="sMAPE", show_right_label=True)
        else:
            plot_dynamics(ax, frame, xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel="sMAPE")
        ax.set_title(f"{title} · N=1k", fontsize=7.0, pad=3)
        panel_label(ax, chr(ord("a") + idx))
        ax.legend(handles=dynamics_handles(), loc="upper right", fontsize=5.0, ncol=2, handlelength=1.2,
                  columnspacing=0.6, borderaxespad=0.1)
        fig_p.subplots_adjust(left=0.19, right=0.96, bottom=0.20, top=0.86)
        save_figure(fig_p, out / f"panel_{chr(ord('a') + idx)}")


if __name__ == "__main__":
    main()
