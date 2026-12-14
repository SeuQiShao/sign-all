"""Draw Supplementary Fig. S3 from the CSV files in plot_data."""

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


def plot_low_rank_panel(ax: plt.Axes, frame: pd.DataFrame, network: str, *, ylabel: bool) -> None:
    order = ["Gene", "Kuramoto", "SIS", "HR", "FHN", "Rossler"]
    sub = frame[frame["network"].str.lower() == network.lower()].copy()
    sub["order"] = pd.Categorical(sub["dynamics"], order, ordered=True)
    sub = sub.sort_values("order")
    x = np.arange(len(sub))
    ax.bar(x, sub["mean"], width=0.72, color=[DYN_COLORS[d] for d in sub["dynamics"]], alpha=0.9,
           edgecolor="none")
    ax.errorbar(x, sub["mean"], yerr=0.5 * sub["std"], fmt="none", ecolor="#555555", capsize=1.6,
                linewidth=0.45)
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(sub) - 0.4)
    ax.set_ylim(0, 0.6 if network.lower() == "dscm" else 0.2)
    ax.set_xlabel(network.upper(), labelpad=1.0)
    if ylabel:
        ax.set_ylabel("sMAPE")
    style_axis(ax)


def plot_missing_panel(ax: plt.Axes, frame: pd.DataFrame, *, xlabel: str, ylabel: str | None,
                       xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    for dynamics in DYNAMICS:
        sub = frame[frame["dynamics"] == dynamics].sort_values("x")
        if sub.empty:
            continue
        x = sub["x"].to_numpy(float)
        y = sub["mean"].to_numpy(float)
        s = sub["std"].to_numpy(float)
        ax.fill_between(x, np.maximum(y - s, 0), y + s, color=DYN_COLORS[dynamics], alpha=0.13, linewidth=0)
        ax.plot(x, y, color=DYN_COLORS[dynamics], lw=0.82, linestyle=DYN_STYLES[dynamics],
                marker=DYN_MARKERS[dynamics], markersize=1.9, markerfacecolor="white", markeredgewidth=0.4)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    style_axis(ax)


def main() -> None:
    out = OUT / "FigS3_network_benchmark"
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 4.0), squeeze=False)

    for stale_label in "ijkl":
        for suffix in (".svg", ".pdf", ".png"):
            (out / f"panel_{stale_label}{suffix}").unlink(missing_ok=True)
    lowrank = read_csv("low_rank_network.csv")
    networks = ["dscm", "rgm", "rpg", "sbm"]
    for col, network in enumerate(networks):
        ax = axes[0, col]
        plot_low_rank_panel(ax, lowrank, network, ylabel=col == 0)
        panel_label(ax, chr(ord("a") + col))


    missing_specs = [
        ("missing_nodes_1k.csv", "Missing nodes (%)", (0, 21), "e"),
        ("missing_nodes_100k.csv", "Missing nodes (%)", (0, 21), "f"),
        ("missing_links_1k.csv", "Missing links (%)", (0, 42), "g"),
        ("missing_links_100k.csv", "Missing links (%)", (0, 42), "h"),
    ]
    missing_frames = [read_csv(name) for name, _, _, _ in missing_specs]
    missing_ylim = (0.0, 1.0)
    for col, (spec, frame) in enumerate(zip(missing_specs, missing_frames)):
        name, xlabel, xlim, label = spec
        plot_missing_panel(axes[1, col], frame, xlabel=xlabel, ylabel="sMAPE" if col == 0 else None,
                           xlim=xlim, ylim=missing_ylim)
        panel_label(axes[1, col], label)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.16, top=0.82, wspace=0.31, hspace=0.48)
    fig.legend(handles=dynamics_handles(), loc="upper center", bbox_to_anchor=(0.50, 0.985), ncol=6,
               fontsize=5.0, handlelength=1.45, columnspacing=0.85, borderaxespad=0.0)
    save_figure(fig, out / "FigS3_network_benchmark")
    # Independent panels retain a local legend so they remain interpretable.
    for idx, (network, label) in enumerate(zip(networks, "abcd")):
        fig_p, ax = plt.subplots(figsize=(2.1, 1.75))
        plot_low_rank_panel(ax, lowrank, network, ylabel=True)
        panel_label(ax, label)
        ax.legend(handles=[Patch(color=DYN_COLORS[d], label=d) for d in DYNAMICS], loc="upper left", fontsize=5.0,
                  ncol=2, handlelength=0.8, columnspacing=0.45)
        fig_p.subplots_adjust(left=0.17, right=0.97, bottom=0.19, top=0.92)
        save_figure(fig_p, out / f"panel_{label}")
    for idx, (name, xlabel, xlim, label) in enumerate(missing_specs):
        fig_p, ax = plt.subplots(figsize=(2.1, 1.75))
        plot_missing_panel(ax, read_csv(name), xlabel=xlabel, ylabel="sMAPE", xlim=xlim, ylim=missing_ylim)
        panel_label(ax, label)
        ax.legend(handles=dynamics_handles(), loc="upper right", fontsize=5.0, ncol=2, handlelength=0.85,
                  columnspacing=0.45)
        fig_p.subplots_adjust(left=0.18, right=0.97, bottom=0.20, top=0.92)
        save_figure(fig_p, out / f"panel_{label}")


if __name__ == "__main__":
    main()
