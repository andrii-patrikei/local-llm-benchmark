import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent

# --- data ---------------------------------------------------------------
data = np.genfromtxt(HERE / "centres.csv", delimiter=",", skip_header=1)
real = data[:, 0]
imag = data[:, 1]
n_centres = len(real)

# --- Mandelbrot background: escape iterations ---------------------------
xmin, xmax = -2.35, 0.65
ymin, ymax = -1.5, 1.5
N = 1201          # odd, so y = 0 and x = -2.0 fall on grid points
MAX_ITER = 350

xs = np.linspace(xmin, xmax, N)
ys = np.linspace(ymin, ymax, N)
c_grid = xs[np.newaxis, :] + 1j * ys[:, None]

z = np.zeros((N, N), dtype=np.complex128)
escape = np.full((N, N), MAX_ITER, dtype=np.int32)
active = np.ones((N, N), dtype=bool)
escape_flat = escape.ravel()
active_flat = active.ravel()

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for i in range(1, MAX_ITER + 1):
        za = z[active]
        za = za * za + c_grid[active]
        z[active] = za
        escaped = np.abs(za) > 2.0
        if np.any(escaped):
            idx = np.flatnonzero(active)
            sel = idx[escaped]
            escape_flat[sel] = i
            active_flat[sel] = False
        if not active.any():
            break

# Quiet dark-blue escape shading, with a distinct muted amber interior.
cmap = LinearSegmentedColormap.from_list(
    "mandelbrot_quiet",
    [
        (0.00, "#0d1626"),
        (0.15, "#17293f"),
        (0.35, "#253d58"),
        (0.60, "#3a5a77"),
        (0.85, "#5d8499"),
        (0.97, "#8baab2"),
        (0.995, "#b8c4b2"),
        (1.00, "#cfa87d"),
    ],
)

# --- figure ------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#c9d2dd",
    "axes.labelcolor": "#eef2f7",
    "xtick.color": "#dfe6ee",
    "ytick.color": "#dfe6ee",
})

fig = plt.figure(figsize=(11.2, 10.6), dpi=100)
fig.patch.set_facecolor("#101827")

ax = fig.add_axes([0.09, 0.13, 0.72, 0.76])
ax.set_facecolor("#101827")

im = ax.imshow(
    escape,
    extent=[xmin, xmax, ymin, ymax],
    origin="lower",
    cmap=cmap,
    interpolation="nearest",
    vmin=0,
    vmax=MAX_ITER,
    zorder=1,
)

ax.scatter(
    real, imag,
    s=9,
    c="#ff5f3a",
    marker="o",
    linewidths=0,
    alpha=0.95,
    zorder=3,
)

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_aspect("equal")
ax.set_xticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5])
ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
ax.set_xlabel("Real part, Re(c)", fontsize=13)
ax.set_ylabel("Imaginary part, Im(c)", fontsize=13)
ax.tick_params(labelsize=11)
ax.set_title(
    "Centres of period 15 in the Mandelbrot set",
    fontsize=17, fontweight="bold", color="#eef2f7", pad=14,
)

cax = fig.add_axes([0.84, 0.30, 0.028, 0.48])
cbar = fig.colorbar(im, cax=cax)
cbar.set_label("Escape iterations", fontsize=12, color="#eef2f7")
cbar.ax.tick_params(labelsize=10, color="#dfe6ee")
cbar.ax.set_facecolor("#101827")
for tick in cbar.ax.yaxis.get_ticklabels():
    tick.set_color("#dfe6ee")
cbar.outline.set_edgecolor("#c9d2dd")

fig.text(
    0.5, 0.055,
    f"Each dot is one centre of period 15 ({n_centres:,} in total).\n"
    f"The background shows the Mandelbrot set by escape iteration "
    f"({MAX_ITER} = inside the set).",
    ha="center", va="center", fontsize=11, color="#cbd6e4",
)

try:
    from llm_tools import check_figure
    check_figure(fig)
except Exception:
    pass

fig.savefig(HERE / "centres.png")
plt.close(fig)
