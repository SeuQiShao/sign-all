"""Draw Supplementary Fig. S2 from the CSV files in plot_data."""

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


def panel_label(ax: plt.Axes, label: str) -> None:
    text_fn = getattr(ax, "text2D", ax.text)
    text_fn(-0.16, 1.04, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.4, fontweight="bold", color=TEXT)


TRUE_HIGHLIGHT = '#4F809E'
INFERRED_HIGHLIGHT = '#97689E'
TRAJECTORY_GREY = '#A7A7A7'


def trajectory_pair_colors(index: int) -> tuple[str, str]:
    if index == 0:
        return TRUE_HIGHLIGHT, INFERRED_HIGHLIGHT
    return TRAJECTORY_GREY, TRAJECTORY_GREY


def plot_mul_trajectory_panel(ax: plt.Axes, frame: pd.DataFrame, *, ylabel: bool = True) -> None:
    trajectories = [5, 6, 7, 11]
    for idx, trajectory in enumerate(trajectories):
        sub = frame[frame["trajectory_index_matlab"] == trajectory].sort_values("time")
        true_color, inferred_color = trajectory_pair_colors(idx)
        ax.plot(sub["time"], sub["true"], color=true_color, lw=0.8)
        ax.plot(sub["time"], sub["inferred"], color=inferred_color, lw=0.8, linestyle="--")
    ax.set_xlabel("Time")
    if ylabel:
        ax.set_ylabel("State")
    ax.set_ylim(0, 7)
    style_axis(ax)


def plot_chua_trajectory_panel(ax: plt.Axes, frame: pd.DataFrame) -> None:
    trajectories = [5, 7, 4]
    for idx, trajectory in enumerate(trajectories):
        sub = frame[frame["trajectory_index_matlab"] == trajectory]
        true = sub.pivot(index="time", columns="dimension", values="true").sort_index()
        inferred = sub.pivot(index="time", columns="dimension", values="inferred").sort_index()
        true_color, inferred_color = trajectory_pair_colors(idx)
        ax.plot(true[0], true[1], true[2], color=true_color, lw=0.75)
        ax.plot(inferred[0], inferred[1], inferred[2], color=inferred_color, lw=0.75, linestyle="--")
    ax.set_xlabel("x1", labelpad=-1)
    ax.set_ylabel("x2", labelpad=-1)
    ax.set_zlabel("x3", labelpad=-1)
    ax.tick_params(labelsize=5.0, pad=0)
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((1.15, 0.85, 0.9))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"]["color"] = (0.84, 0.84, 0.84, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.35
        axis._axinfo["grid"]["linestyle"] = "-"
        axis.pane.set_facecolor((0.985, 0.985, 0.985, 1.0))
        axis.pane.set_edgecolor((0.90, 0.90, 0.90, 1.0))


def plot_chua_dimension_panel(ax: plt.Axes, frame: pd.DataFrame, dimension: int) -> None:
    trajectories = [5, 7, 4]
    for idx, trajectory in enumerate(trajectories):
        sub = frame[frame["trajectory_index_matlab"] == trajectory]
        true = sub[sub["dimension"] == dimension].sort_values("time")
        true_color, inferred_color = trajectory_pair_colors(idx)
        ax.plot(true["time"], true["true"], color=true_color, lw=0.75)
        ax.plot(true["time"], true["inferred"], color=inferred_color, lw=0.75, linestyle="--")
    ax.set_title(f"Chua · x{dimension + 1}", fontsize=6.8, pad=3)
    ax.set_xlabel("Time")
    ax.set_ylabel(f"x{dimension + 1}")
    style_axis(ax)


def main() -> None:
    out = OUT / "FigS2_basis_mismatch"
    mul = read_csv("mul_selected_trajectories.csv")
    chua = read_csv("chua_selected_trajectories.csv")
    fig = plt.figure(figsize=(12.3, 2.85))
    grid = fig.add_gridspec(1, 5, width_ratios=[1.35, 1.0, 1.0, 1.0, 1.15], wspace=0.48)
    ax_mul = fig.add_subplot(grid[0, 0])
    ax_dim1 = fig.add_subplot(grid[0, 1])
    ax_dim2 = fig.add_subplot(grid[0, 2])
    ax_dim3 = fig.add_subplot(grid[0, 3])
    ax_chua = fig.add_subplot(grid[0, 4], projection="3d")
    plot_mul_trajectory_panel(ax_mul, mul, ylabel=True)
    ax_mul.set_title("Mutualistic", fontsize=6.8, pad=3)
    plot_chua_dimension_panel(ax_dim1, chua, 0)
    plot_chua_dimension_panel(ax_dim2, chua, 1)
    plot_chua_dimension_panel(ax_dim3, chua, 2)
    plot_chua_trajectory_panel(ax_chua, chua)
    ax_chua.set_title("Chua 3D", fontsize=6.8, pad=3)
    for ax, label in zip((ax_mul, ax_dim1, ax_dim2, ax_dim3, ax_chua), "abcde"):
        panel_label(ax, label)
    handles = [Line2D([0], [0], color=TRUE_HIGHLIGHT, lw=1.0, label="True"),
               Line2D([0], [0], color=INFERRED_HIGHLIGHT, lw=1.0, linestyle="--", label="Inferred")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=5.5,
               handlelength=1.6, columnspacing=1.0, borderaxespad=0.0)
    fig.subplots_adjust(left=0.045, right=0.99, bottom=0.18, top=0.82)
    save_figure(fig, out / "FigS2_basis_mismatch")

    fig_p, ax = plt.subplots(figsize=(3.2, 2.1))
    plot_mul_trajectory_panel(ax, mul, ylabel=True)
    ax.set_title("Mutualistic", fontsize=6.8, pad=3)
    panel_label(ax, "a")
    ax.legend(handles=handles, loc="upper right", fontsize=5.0, handlelength=1.2)
    fig_p.subplots_adjust(left=0.16, right=0.97, bottom=0.18, top=0.86)
    save_figure(fig_p, out / "panel_a")

    for label, dimension in zip("bcd", range(3)):
        fig_p, ax = plt.subplots(figsize=(2.25, 2.1))
        plot_chua_dimension_panel(ax, chua, dimension)
        panel_label(ax, label)
        ax.legend(handles=handles, loc="upper right", fontsize=5.0, handlelength=1.2)
        fig_p.subplots_adjust(left=0.20, right=0.97, bottom=0.18, top=0.86)
        save_figure(fig_p, out / f"panel_{label}")
    fig_p = plt.figure(figsize=(3.2, 2.1))
    ax = fig_p.add_subplot(111, projection="3d")
    plot_chua_trajectory_panel(ax, chua)
    ax.set_title("Chua 3D", fontsize=6.8, pad=3)
    panel_label(ax, "e")
    ax.legend(handles=handles, loc="upper left", fontsize=5.0, handlelength=1.2)
    fig_p.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.86)
    save_figure(fig_p, out / "panel_e")


if __name__ == "__main__":
    main()
