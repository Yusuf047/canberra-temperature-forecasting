"""Draw the README figures from the saved report tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b8b8b8"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "legend.frameon": False, "savefig.dpi": 160,
    "xtick.major.size": 0, "ytick.major.size": 0, "text.parse_math": False,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def error_by_day():
    t = pd.read_csv(REPORTS / "test_mae_by_day.csv")
    neural = t.columns[-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, colour, label, dy in (("Persistence", GREY, "Same as today", 0), ("Climatology", AQUA, "Seasonal average", 0.03),
                                    ("Ridge regression", ORANGE, "Ridge regression", 0), (neural, BLUE, "GRU network", -0.03)):
        ax.plot(t["day_ahead"], t[name], color=colour, lw=2, marker="o", ms=6, label=label)
    ax.set(title="Forecast error by day ahead, 2024 to 2026", xlabel="Days ahead",
           ylabel="Mean absolute error (°C)", xticks=range(1, 8), ylim=(1.8, 4.2))
    ax.grid(axis="y")
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.62))
    save(fig, "error_by_day.png")


def error_by_temperature():
    t = pd.read_csv(REPORTS / "day1_error_by_band.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(t["band"], t["mean_error"], color=[BLUE if v < 0 else ORANGE for v in t["mean_error"]], width=0.6)
    ax.axhline(0, color=INK, lw=1)
    for i, r in t.iterrows():
        ax.text(i, r["mean_error"] + (0.12 if r["mean_error"] > 0 else -0.12), f"{r['mean_error']:+.1f}", ha="center",
                va="bottom" if r["mean_error"] > 0 else "top")
        ax.text(i, 2.35, f"{r['days']:.0f} days", ha="center", color=MUTED, fontsize=9)
    ax.set(title="Next-day forecasts run too warm on cool days and too cool on hot days",
           xlabel="Observed maximum temperature (°C)", ylabel="Average error (°C)", ylim=(-3.6, 2.7))
    ax.grid(axis="y")
    save(fig, "error_by_temperature.png")


if __name__ == "__main__":
    error_by_day()
    error_by_temperature()
