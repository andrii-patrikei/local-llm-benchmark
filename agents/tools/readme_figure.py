"""Draw images/agents_results.png for the main README, from the result files (needs matplotlib).

  python tools/readme_figure.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AGENTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AGENTS)
from tools.build_results_page import forecast, movement  # noqa: E402

BLUE, ORANGE, GREY, INK, SOFT, GRID = "#257de0", "#f47230", "#a4a8a3", "#191919", "#5c5f5c", "#e9ebe7"


def main(out=os.path.join(AGENTS, "..", "images", "agents_results.png")):
    plt.rcParams.update({"font.family": ["Inter", "Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.edgecolor": GREY, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.12, 1], "wspace": .3})
    rows = movement(os.path.join(AGENTS, "experiments", "movement_reading", "accuracy.csv"))["rows"]
    for i, (name, r, is_map, _) in enumerate(rows):
        v = 100 * float(r["mean"])
        a.barh(i, v, height=.56, color=BLUE if is_map else GREY)
        a.text(v + 1.2, i, f"{v:.1f}%", va="center", fontweight="bold")
    a.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xlim=(0, 100), xticks=[])
    a.invert_yaxis()
    a.tick_params(length=0)
    for s in ("top", "right", "bottom"):
        a.spines[s].set_visible(False)
    a.set_title("Same map, better reading: 82% becomes 87%", loc="left", fontweight="bold", fontsize=13, pad=26)
    a.text(0, 1.03, "Movement recordings of unseen children in the right group", transform=a.transAxes, color=SOFT, fontsize=10.5)

    f = forecast(os.path.join(AGENTS, "experiments", "meanfield", "conditions.csv"))
    b.plot([0, 100], [0, 100], color=GREY, lw=1, zorder=1)
    for new, color, label in ((0, BLUE, "Earlier experiments"), (1, ORANGE, "New settings, forecast saved first")):
        p = [x for x in f["points"] if x[2] == new]
        b.scatter([100 * x[0] for x in p], [100 * x[1] for x in p], s=34, color=color, edgecolor="white", linewidth=.7, label=label, zorder=2 + new)
    b.set(xlim=(-2, 102), ylim=(-2, 102), xlabel="Forecast (%)", ylabel="Experiment (%)", xticks=range(0, 101, 25), yticks=range(0, 101, 25))
    b.grid(axis="y", color=GRID)
    b.set_axisbelow(True)
    b.tick_params(length=0, labelcolor=SOFT)
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.legend(frameon=False, loc="lower right", handletextpad=.2, fontsize=10.5)
    b.set_title("How much does a map forget? 359 settings", loc="left", fontweight="bold", fontsize=13, pad=26)
    b.text(0, 1.03, "Share of its nodes a class keeps when it is no longer shown", transform=b.transAxes, color=SOFT, fontsize=10.5)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white", pad_inches=.2)
    print(os.path.normpath(out), os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
