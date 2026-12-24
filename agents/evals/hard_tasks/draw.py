"""One sheet with a picture of every task of the hard exam, drawn from the files that the programs have written.

    gallery({"islands": folder, ...}, "gallery.jpg")             # a folder with the output of a right program, for each task that has one

What the files do not hold is drawn as a thin background: the Mandelbrot set behind the islands, the orbit diagram behind the road into chaos.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, LINE = "#191919", "#666666", "#c2c2c2"
BLUE, KINDS = "#257de0", ["#257de0", "#f47230", "#00b894", "#f2a600"]


def lines(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, skipinitialspace=True))


def numbers(folder):
    with open(os.path.join(folder, "results.json"), encoding="utf-8-sig") as f:
        return json.load(f)


def deepzoom(ax, folder):
    c = np.fromfile(os.path.join(folder, "counts.bin"), "<u2").reshape(160, 240)
    outside = np.sort(c[c > 0])
    ax.imshow(np.ma.masked_equal(np.searchsorted(outside, c) / outside.size * (c > 0), 0), cmap="twilight_shifted", interpolation="nearest", aspect="auto")
    ax.set_facecolor("black")
    return "Deep zoom", "a tiny copy of the Mandelbrot set, 1e-50 wide"


def buddhabrot(ax, folder):
    m = np.fromfile(os.path.join(folder, "maps.bin"), "<u4").reshape(3, 400, 400).astype(float)
    ax.imshow(np.stack([np.clip(m[k] / np.quantile(m[k], 0.995), 0, 1) ** 0.6 for k in (2, 1, 0)], 2)[8:392], aspect="auto")
    return "Buddhabrot", f"{numbers(folder)['visits'][2] / 1e6:.1f} million visits in three maps"


def islands(ax, folder):
    x, y = np.meshgrid(np.linspace(-2, 0.5, 700), np.linspace(1.25, -1.25, 700))
    c, z, inside = x + 1j * y, np.zeros_like(x, complex), np.ones(x.shape, bool)
    for _ in range(80):
        z[inside] = z[inside] ** 2 + c[inside]
        inside &= abs(z) <= 2
    ax.imshow(np.where(inside, 0.80, 1.0), cmap="gray", vmin=0, vmax=1, extent=(-2, 0.5, -1.25, 1.25), aspect="auto")
    rows = lines(folder, "islands.csv")[1:]                    # without the main one
    px = [-2 + (int(r["left"]) + int(r["right"])) / 2 / 8192 for r in rows]
    py = [(10240 - (int(r["top"]) + int(r["bottom"])) / 2) / 8192 for r in rows]
    ax.scatter(px, py, s=[max(3, 0.5 * int(r["size"]) ** 0.7) for r in rows], color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    return "Islands", f"{int(numbers(folder)['islands']):,} islands, blue: the largest ones"


def centres(ax, folder):
    rows = lines(folder, "centres.csv")
    ax.scatter([float(r["x"]) for r in rows], [float(r["y"]) for r in rows], s=2.2, color=BLUE, linewidth=0)
    ax.set_xlim(-2.08, 0.55)
    ax.set_ylim(-1.25, 1.25)
    return "Centres", f"all {len(rows):,} points of period 12"


def doubling(ax, folder):
    a = [float(r["a"]) for r in lines(folder, "steps.csv")]
    end = float(numbers(folder)["limit"])
    far = np.geomspace(0.9, 1e-7, 900)                         # how far a is before the limit: every doubling gets the same width
    x = np.full(900, 0.3)
    for _ in range(3000):
        x = 1 - (end - far) * x ** 4
    for _ in range(256):
        x = 1 - (end - far) * x ** 4
        ax.plot(far, x, ",", color=INK, alpha=0.35)
    for v in a[:8]:
        ax.axvline(end - v, color=BLUE, linewidth=1)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 1e-7)
    return "Road into chaos", "blue: a(1) to a(8), each step about 7.28 times shorter"


def recurrence(ax, folder):
    s = np.loadtxt(os.path.join(HERE, "input", "signal.csv"), skiprows=1)[:950].astype(int)
    v = np.stack([s[:900], s[25:925], s[50:950]])
    near = (abs(v[:, :, None] - v[:, None]) <= 1400).all(0)
    i = np.arange(900)
    ax.imshow(np.where(near, np.where(abs(i[:, None] - i) >= 118, 0.12, 0.82), 1.0), cmap="gray", vmin=0, vmax=1, origin="lower", aspect="auto", interpolation="antialiased")
    return "Recurrence", "black: the signal is back at an old place"


def dtwsom(ax, folder):
    curves, kind = {}, {}
    for r in lines(os.path.join(HERE, "input"), "recordings.csv"):
        curves.setdefault(r["recording"], []).append((float(r["a"]), float(r["b"])))
        kind[r["recording"]] = r["kind"]
    names, place = sorted(set(kind.values())), lambda k, p: (np.array(p) + [4.2 * (k % 5), -3.6 * (k // 5)]).T
    for r in lines(folder, "nodes.csv"):
        key = str(int(float(r["recording"])))
        ax.plot(*place(int(float(r["node"])), curves[key]), color=KINDS[names.index(kind[key])], linewidth=0.5, alpha=0.7)
    nodes = {}
    for r in lines(folder, "weights.csv"):
        nodes.setdefault(int(float(r["node"])), []).append((float(r["a"]), float(r["b"])))
    for k, p in nodes.items():
        ax.plot(*place(k, p), color=INK, linewidth=1.4)
    for color, name in zip(KINDS, names):
        ax.plot([], [], color=color, linewidth=2, label=name)
    ax.legend(loc="lower center", ncols=4, fontsize=8, frameon=False, labelcolor=SOFT, bbox_to_anchor=(0.5, -0.02), handlelength=1.2, columnspacing=1.2)
    ax.set_ylim(-14.2, 2.2)
    return "Map of movements", "black: what each of the 20 nodes has learned"


def hexsom(ax, folder):
    from matplotlib.collections import PolyCollection
    rows = lines(folder, "nodes.csv")
    u, group = np.array([float(r["u"]) for r in rows]), np.array([int(float(r["group"])) for r in rows])
    r, c = np.divmod(np.arange(120), 12)
    x, y = c + r % 2 / 2, r * np.sqrt(3) / 2
    turn = np.pi / 6 + np.arange(6) * np.pi / 3                # the corners of a hexagon with a corner at the top
    corner = np.stack([np.cos(turn), np.sin(turn)], 1) / np.sqrt(3)
    ax.add_collection(PolyCollection([corner + [a, b] for a, b in zip(x, y)], array=u, cmap="Blues", edgecolor="white", linewidth=0.8))
    for k in range(120):                                       # a dark line between two groups, also over the edge of the picture
        for side, (dx, dy) in enumerate(((0.5, 1), (-0.5, 1), (-1, 0), (-0.5, -1), (0.5, -1), (1, 0))):
            m = (r[k] + dy) % 10 * 12 + int(np.floor(x[k] + dx)) % 12
            if group[int(m)] != group[k]:
                ax.plot(*(corner[[side, (side + 1) % 6]] + [x[k], y[k]]).T, color=INK, linewidth=1.8, solid_capstyle="round")
    for g in range(6):
        inside = np.flatnonzero(group == g)
        mid = inside[((x[inside] - np.median(x[inside])) ** 2 + (y[inside] - np.median(y[inside])) ** 2).argmin()]
        ax.text(x[mid], y[mid], str(g), ha="center", va="center", fontsize=12, fontweight="bold", color=INK, bbox={"boxstyle": "circle,pad=0.15", "facecolor": "white", "edgecolor": "none"})
    ax.set_xlim(-0.7, 12.2)
    ax.set_ylim(8.5, -0.7)
    ax.set_aspect("equal", anchor="N")
    return "Hexagonal map", "6 groups, they go on over the edge"


TASKS = [deepzoom, buddhabrot, islands, centres, doubling, recurrence, dtwsom, hexsom]


def gallery(folders, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(18, 10.2), dpi=100)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02, wspace=0.05, hspace=0.18)
    for ax, draw in zip(axes.flat, TASKS):
        name, text = draw.__name__, "no right program yet"
        if name in folders:
            name, text = draw(ax, folders[name])
        else:
            ax.set_facecolor("#efefef")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.minorticks_off()
        for side in ax.spines.values():
            side.set_visible(draw not in (deepzoom, buddhabrot, hexsom))
            side.set_color(LINE)
        ax.set_title(name, loc="left", fontsize=14, fontweight="bold", color=INK, pad=22)
        ax.annotate(text, (0, 1), (0, 6), "axes fraction", "offset points", fontsize=10.5, color=SOFT)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, pil_kwargs={"quality": 88} if str(path).endswith(".jpg") else None)
    plt.close(fig)
