"""Plot the SOM from the saved files (matplotlib PNG + Plotly HTML).

Grid orientation in every panel: row 0 at the TOP, column 0 at the LEFT,
cell centres at integer coordinates (x = column 0..4, y = row 0..7).
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROWS, COLS = 8, 5
EXTENT = (-0.5, COLS - 0.5, ROWS - 0.5, -0.5)   # (left, right, bottom, top) with origin="upper"

with open("som_weights.csv", newline="") as f:
    r = csv.reader(f)
    wcols = next(r)
    wrows = list(r)
with open("node_assignments.csv", newline="") as f:
    r = csv.reader(f)
    acols = next(r)
    arows = list(r)
U = np.loadtxt("umatrix.csv", delimiter=",")
print("U.shape", U.shape)

COMP = "Petal.Length"
ci = wcols.index(COMP)
print("component plane column:", wcols[ci], "(index", ci, "of", wcols, ")")
node_rc = np.array([[int(w[1]), int(w[2])] for w in wrows])
comp = np.zeros((ROWS, COLS))
comp[node_rc[:, 0], node_rc[:, 1]] = [float(w[ci]) for w in wrows]
print("comp.shape", comp.shape)

print("sample columns used:", acols[1], acols[3], acols[4])
species = np.array([a[1] for a in arows])
brow = np.array([int(a[3]) for a in arows])
bcol = np.array([int(a[4]) for a in arows])
rng = np.random.default_rng(1)
jit_r = brow + rng.uniform(-0.33, 0.33, len(arows))
jit_c = bcol + rng.uniform(-0.33, 0.33, len(arows))

style = {"setosa": ("tab:blue", "o"), "versicolor": ("tab:orange", "s"), "virginica": ("tab:green", "^")}


def grid_axes(ax, title):
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])          # row 0 at top
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlabel("grid column")
    ax.set_ylabel("grid row")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)


fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), constrained_layout=True)

im = axes[0].imshow(U, origin="upper", extent=EXTENT, cmap="viridis")
grid_axes(axes[0], "U-matrix\n(mean dist. to 8 neighbours, 4 features)")
fig.colorbar(im, ax=axes[0], shrink=0.8, label="distance (z-units)")

ax = axes[1]
ax.imshow(np.zeros((ROWS, COLS)), origin="upper", extent=EXTENT, cmap="Greys", vmin=0, vmax=10)
for sp, (colr, mk) in style.items():
    m = species == sp
    ax.scatter(jit_c[m], jit_r[m], c=colr, marker=mk, s=22, edgecolors="k", linewidths=0.4,
               label=f"{sp} (n={m.sum()})")
for k in range(COLS + 1):
    ax.axvline(k - 0.5, color="lightgrey", lw=0.6)
for k in range(ROWS + 1):
    ax.axhline(k - 0.5, color="lightgrey", lw=0.6)
grid_axes(ax, "Samples on their BMU\n(jittered inside the cell)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8, frameon=False)

im = axes[2].imshow(comp, origin="upper", extent=EXTENT, cmap="coolwarm")
grid_axes(axes[2], f"Component plane: {COMP}\n(z-scored weight)")
fig.colorbar(im, ax=axes[2], shrink=0.8, label=f"{COMP} (z)")

fig.savefig("som_plots_full.png", dpi=100)
fig.savefig("som_plots.png", dpi=50)   # 600 px preview
print("saved som_plots.png")

# interactive version
import plotly.graph_objects as go
from plotly.subplots import make_subplots

pf = make_subplots(rows=1, cols=3, subplot_titles=("U-matrix", "Samples on BMU", f"Component: {COMP}"))
pf.add_trace(go.Heatmap(z=U, colorscale="Viridis", showscale=False), 1, 1)
for sp, (colr, mk) in style.items():
    m = species == sp
    pf.add_trace(go.Scatter(x=jit_c[m], y=jit_r[m], mode="markers", name=sp,
                            marker=dict(symbol={"o": "circle", "s": "square", "^": "triangle-up"}[mk]),
                            text=[f"sample {a[0]}, node {a[2]}" for a, mm in zip(arows, m) if mm]), 1, 2)
pf.add_trace(go.Heatmap(z=comp, colorscale="RdBu_r", showscale=False), 1, 3)
for c in (1, 2, 3):
    pf.update_yaxes(autorange="reversed", range=[ROWS - 0.5, -0.5], row=1, col=c, title_text="grid row")
    pf.update_xaxes(range=[-0.5, COLS - 0.5], row=1, col=c, title_text="grid column")
pf.write_html("som_plots.html", include_plotlyjs=True)
print("saved som_plots.html")
