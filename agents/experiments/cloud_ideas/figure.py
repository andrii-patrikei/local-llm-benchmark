"""Draws progress.png: the best method so far against the number of ideas tried. Needs matplotlib."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
START, LIMIT = 88.715, 95.485                       # the start; a linear rule that sees the labels, same splits
INK, SOFT, GRID = "#1a1a1a", "#666666", "#e7e7e7"


def steps(kept, last):
    x, y, now = [0], [START], START
    for n, value in kept:
        x, y, now = x + [n, n], y + [now, value], value
    return x + [last], y + [now]


def main():
    with open(os.path.join(HERE, "ideas.jsonl"), encoding="utf-8") as f:
        ideas = [json.loads(x) for x in f]
    with open(os.path.join(HERE, "qwen.json"), encoding="utf-8") as f:
        qwen = json.load(f)
    of = {m: [i for i in ideas if i["model"] == m] for m in ("haiku", "sonnet", "opus")}
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=160)
    ax.axhline(LIMIT, color=SOFT, lw=1.5, dashes=(6, 4), zorder=1)
    ax.text(90, LIMIT - 0.18, "a simple rule that sees the labels: 95.5%", ha="right", va="top", fontsize=10.5, color=SOFT)
    x, y = steps([(k["n"], 100 * k["search"]) for k in qwen["kept"]], qwen["ideas"])
    ax.plot(x, y, color="#f47230", lw=2, zorder=3)
    ax.text(89, y[-1] - 0.35, f"Qwen on the PC, {qwen['ideas']} ideas: {y[-1]:.1f}%", ha="right", va="top", fontsize=11, color=INK)
    n = max(len(of["haiku"]), len(of["sonnet"]))
    ax.plot([0, n], [START, START], color="#8a8a8a", lw=5, alpha=0.45, solid_capstyle="round", zorder=2)
    ax.annotate("Haiku and Sonnet, 20 ideas each:\nnothing good enough to keep", (n - 6, START), (24, 90.4), fontsize=11, color=INK, va="center", arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.8})
    x, y = steps([(i["n"], 100 * i["search"]) for i in of["opus"] if i["accepted"]], len(of["opus"]))
    ax.plot(x, y, color="#257de0", lw=2.6, zorder=4)
    ax.plot(x[-1], y[-1], "o", ms=8, color="#257de0", mec="white", mew=2, zorder=5)
    ax.text(x[-1] + 1.5, y[-1] + 0.12, f"Opus, {len(of['opus'])} ideas: {y[-1]:.1f}%", fontsize=11, color=INK, va="bottom")
    ax.plot(0, START, "o", ms=7, color=INK, mec="white", mew=1.5, zorder=6)
    ax.set(xlim=(-1, 91), ylim=(88, 97.4), xlabel="Ideas tried")
    ax.set_yticks(range(88, 98, 2), [f"{v}%" for v in range(88, 98, 2)])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=10.5, colors=SOFT)
    ax.xaxis.label.set(color=SOFT, fontsize=11)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.spines["bottom"].set(visible=True, color="#c2c2c2")
    ax.set_title("Best method so far: movement recordings of unseen children in the right group\n(two hardest feature sets, no labels used)", loc="left", fontsize=11.5, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "progress.png"))


if __name__ == "__main__":
    main()
