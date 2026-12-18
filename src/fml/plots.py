"""Matplotlib charts for the README figures: one quiet house style, thin marks, direct labels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

FIG_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"

# Categorical order is fixed (validated for colour-vision deficiency); never cycle it.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#b3b3b3"


def apply_style() -> None:
    """Set the house style for every chart in the repo."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
        }
    )


def save(fig: Figure, name: str) -> Path:
    """Save a figure as PNG under ``reports/figures`` and return the path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def _end_label(ax: Axes, x, y: float, text: str, color: str) -> None:
    ax.annotate(
        text,
        (x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=TEXT,
        fontweight="bold",
    )
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.5, zorder=4)


def roll_volume_chart(
    volume: pd.DataFrame,
    spread_volume: pd.Series,
    old: str,
    new: str,
    crossover: pd.Timestamp,
    spread_name: str,
    title: str,
) -> Figure:
    """Daily volume of the expiring and next contract, with calendar-spread volume below.

    The x axis has one slot per trading session (no weekend gaps); the slot after the
    last session is marked as the old contract's expiry day.
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.4}
    )
    x = np.arange(len(volume))
    for i, c in enumerate([old, new]):
        s = volume[c].to_numpy() / 1e6
        top.plot(x, s, color=SERIES[i], marker="o", ms=4, mec="white", mew=0.8)
        _end_label(top, x[-1], s[-1], c, SERIES[i])
    cx = int(volume.index.get_loc(crossover))
    for ax in (top, bottom):
        ax.axvline(cx, color=TEXT, lw=1, ls=(0, (3, 3)))
        ax.axvline(len(x), color=NEUTRAL, lw=1, ls=(0, (3, 3)))
    ymax = top.get_ylim()[1] * 1.08
    top.set_ylim(0, ymax)
    top.text(cx, ymax, f" volume crossover\n {crossover:%a %d %b}", va="top", fontsize=8)
    top.text(len(x), ymax, f" {old}\n expires", va="top", fontsize=8, color=MUTED)
    top.set_ylabel("contracts per day (millions)")
    top.set_title(title)

    sv = spread_volume.reindex(volume.index).fillna(0).to_numpy() / 1e6
    bottom.bar(x, sv, width=0.7, color=SERIES[2])
    bottom.set_ylabel("millions")
    bottom.set_title(f"Calendar spread {spread_name}: volume peaks on the same day", fontsize=9)
    labels = [f"{d:%d %b}" for d in volume.index] + [""]
    bottom.set_xticks(np.arange(len(x) + 1)[::2], labels[::2])
    bottom.set_xlim(-0.6, len(x) + 1.6)
    return fig


def roll_timing_chart(events: dict[str, pd.DataFrame]) -> Figure:
    """Dot strip: sessions before expiry at each volume roll, one row per market."""
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(events) + 1.3))
    rng = np.random.default_rng(0)
    for row, ev in enumerate(events.values()):
        x = ev["sessions_left"].to_numpy(dtype=float)
        y = row + rng.uniform(-0.18, 0.18, len(x))
        ax.plot(x, y, "o", ms=6, color=SERIES[0], alpha=0.55, mec="white", mew=0.8)
        med = float(np.median(x))
        ax.text(
            x.max() + 1.2,
            row,
            f"median {med:.0f}  (n={len(x)})",
            va="center",
            fontsize=8,
            color=MUTED,
        )
    ax.set_yticks(range(len(events)), list(events))
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("trading sessions left before the old contract expires, on the day volume moves")
    ax.set_title("When each market rolls, 2018-2026 (one dot per roll)")
    ax.set_xlim(0, None)
    return fig


def stitch_chart(stitched: pd.DataFrame, title: str) -> Figure:
    """Growth of 100: correctly rolled futures position vs naively spliced front-month closes."""
    fig, ax = plt.subplots(figsize=(8, 4))
    true = 100 * (1 + stitched["true_ret"]).cumprod()
    naive = 100 * (1 + stitched["naive_ret"]).cumprod()
    for i, (s, name) in enumerate([(naive, "naive splice"), (true, "rolled position")]):
        ax.plot(s.index, s.values, color=SERIES[i], lw=1.2)
        _end_label(ax, s.index[-1], s.iloc[-1], f"{name}  {s.iloc[-1]:.0f}", SERIES[i])
    ax.set_ylabel("growth of 100")
    ax.set_title(title)
    ax.margins(x=0.01)
    return fig
