# plot_som.py -- plot the SOM results from the CSVs written by som_iris.jl.
# Julia has no plotting package installed (Plots/PyPlot/GR all MISSING), so per
# the task's fallback rule we plot the CSVs with Python matplotlib.
#
# Panels (identical grid orientation in ALL of them):
#   x-axis = map column 1..8 (left to right)
#   y-axis = map row    1..5 (bottom to top)
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

NX, NY = 8, 5
EXTENT = [0.5, NX + 0.5, 0.5, NY + 0.5]

def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]

whdr, wrows = read_csv("som_weights.csv")
ahdr, arows = read_csv("node_assignments.csv")
print("som_weights.csv columns      :", ",".join(whdr))
print("node_assignments.csv columns :", ",".join(ahdr))

W   = np.array([[float(v) for v in r[3:7]] for r in wrows])   # 40 x 4 z-scored
wcol = np.array([int(r[1]) for r in wrows])
wrow = np.array([int(r[2]) for r in wrows])

species = [r[1] for r in arows]
bcol = np.array([int(r[3]) for r in arows])
brow = np.array([int(r[4]) for r in arows])
print("loaded", len(species), "sample assignments and", len(wrows), "node weight vectors")

# ---- U-matrix: mean Euclidean distance over ALL 4 features to 8-neighbours ----
idx = {(int(c), int(r)): i for i, (c, r) in enumerate(zip(wcol, wrow))}

def neighbours(c, r):
    out = []
    for dc in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if dc == 0 and dr == 0:
                continue
            cc, rr = c + dc, r + dr
            if 1 <= cc <= NX and 1 <= rr <= NY:
                out.append((cc, rr))
    return out

U = np.zeros((NY, NX))
for i, (c, r) in enumerate(zip(wcol, wrow)):
    ds = [np.linalg.norm(W[i] - W[idx[(cc, rr)]]) for cc, rr in neighbours(int(c), int(r))]
    U[int(r) - 1, int(c) - 1] = np.mean(ds)
print("U-matrix: sum=%.6f min=%.4f max=%.4f" % (U.sum(), U.min(), U.max()))

CP = 2   # 0-based index into the 4 weight columns
print("component plane column plotted:", whdr[3 + CP], "(iris Petal.Length, z-scored weights)")

STYLE = {"setosa": ("tab:green", "o"),
         "versicolor": ("tab:orange", "s"),
         "virginica": ("tab:purple", "^")}

def text_color_for(cmap, norm, v):
    # pick black/white by the ACTUAL luminance of the cell colour
    r, g, b, _ = cmap(norm(v))
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"

def annotate_cells(ax, M, im):
    for r in range(1, NY + 1):
        for c in range(1, NX + 1):
            v = M[r - 1, c - 1]
            ax.text(c, r, "%.2f" % v, ha="center", va="center", fontsize=7,
                    color=text_color_for(im.cmap, im.norm, v))

def draw_panel(fig, ax, which):
    if which == "u":
        im = ax.imshow(U, origin="lower", extent=EXTENT, cmap="viridis", aspect="equal")
        annotate_cells(ax, U, im)
        ax.set_title("U-matrix (all 4 features)")
        fig.colorbar(im, ax=ax, label="mean dist. to 8-neighbours (4-D)")
    elif which == "samples":
        for x in np.arange(0.5, NX + 1.5, 1.0):
            ax.axvline(x, color="0.85", lw=0.7)
        for y in np.arange(0.5, NY + 1.5, 1.0):
            ax.axhline(y, color="0.85", lw=0.7)
        ax.plot(wcol, wrow, "k.", ms=5, label="node")
        rng = np.random.default_rng(7)                     # fixed jitter seed
        jx = rng.uniform(-0.32, 0.32, len(species))
        jy = rng.uniform(-0.32, 0.32, len(species))
        for sp, (color, marker) in STYLE.items():
            mask = np.array([s == sp for s in species])
            ax.scatter(bcol[mask] + jx[mask], brow[mask] + jy[mask],
                       c=color, marker=marker, s=44, edgecolors="k",
                       linewidths=0.4, label=sp, zorder=3)
        # legend OUTSIDE the axes so that no sample point can be hidden
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
                  framealpha=0.9)
        ax.set_title("Samples at their BMU node (jittered)")
    else:  # component plane
        M = np.array([[W[idx[(c, r)], CP] for c in range(1, NX + 1)]
                      for r in range(1, NY + 1)])
        im = ax.imshow(M, origin="lower", extent=EXTENT, cmap="coolwarm", aspect="equal")
        annotate_cells(ax, M, im)
        ax.set_title("Component plane: %s" % whdr[3 + CP])
        fig.colorbar(im, ax=ax, label="weight (z-scored)")
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_xticks(range(1, NX + 1))
    ax.set_yticks(range(1, NY + 1))
    ax.set_xlabel("map column (1-8)")
    ax.set_ylabel("map row (1-5)")

# ---- full figure ----
fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), constrained_layout=True)
for ax, which in zip(axes, ("u", "samples", "plane")):
    draw_panel(fig, ax, which)
fig.suptitle("SOM 8 x 5 on z-scored iris (10,000 steps)  -  all panels: x = map column 1-8, y = map row 1-5",
             fontsize=11)
fig.savefig("som_plots.png", dpi=140, bbox_inches="tight")
print("saved som_plots.png")

# ---- previews for viewing (<= 600 px wide) ----
full = Image.open("som_plots.png")
w, h = full.size
full.resize((600, max(1, int(h * 600 / w)))).save("som_preview_all.png")
print("saved som_preview_all.png (600 px wide)")

for which, name in (("u", "som_preview_u.png"), ("samples", "som_preview_samples.png"),
                    ("plane", "som_preview_plane.png")):
    f2, ax2 = plt.subplots(figsize=(5.9, 3.0), constrained_layout=True)
    draw_panel(f2, ax2, which)
    f2.savefig(name, dpi=100, bbox_inches="tight")
    plt.close(f2)
    print("saved", name)
