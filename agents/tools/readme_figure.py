"""Draw images/agents_results.png for the main README, from the result files (needs matplotlib).

  python tools/readme_figure.py
"""
import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)     # a missing font is no problem, the next one is taken
import matplotlib.pyplot as plt  # noqa: E402

AGENTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AGENTS)
from tools.build_results_page import forecast, movement  # noqa: E402

BLUE, ORANGE, GREY, INK, SOFT, GRID = "#257de0", "#f47230", "#a4a8a3", "#191919", "#5c5f5c", "#e9ebe7"


def main(out=os.path.join(AGENTS, "..", "images", "agents_results.png")):
    plt.rcParams.update({"font.family": ["Inter", "Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.edgecolor": GREY, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.12, 1], "wspace": .3})
    rows = movement(os.path.join(AGENTS, "experiments", "child_zscore", "accuracy.csv"))["rows"]
    for i, r in enumerate(rows):
        u, v = 100 * float(r["all"]["mean"]), 100 * float(r["own"]["mean"])
        a.plot([u, v], [i, i], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        a.scatter(u, i, s=78, color=GREY, zorder=2, label="Child compared with all children" if i == 0 else None)
        a.scatter(v, i, s=78, color=BLUE, zorder=3, label="Child compared with itself" if i == 0 else None)
        a.text(u - .9, i, f"{u:.0f}%", va="center", ha="right", color=SOFT)
        a.text(v + .9, i, f"{v:.0f}%", va="center", fontweight="bold")
    a.set(yticks=range(len(rows)), yticklabels=[r["name"] for r in rows], xlim=(69, 99), ylim=(len(rows) - .1, -.6), xticks=[])
    a.tick_params(length=0)
    for s in ("top", "right", "bottom", "left"):
        a.spines[s].set_visible(False)
    a.legend(frameon=False, loc="lower left", ncols=2, handletextpad=.1, columnspacing=1.2, fontsize=10.5, bbox_to_anchor=(-.02, -.05))
    a.set_title("One step before the map: 73% becomes 92%", loc="left", fontweight="bold", fontsize=13, pad=26)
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
