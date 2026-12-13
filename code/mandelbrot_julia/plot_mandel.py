# Plot mandel_2000.bin (Julia output) with matplotlib.
# Layout: row 0 = top (y=+1.25) -> imshow(origin="upper"), extent=[-2,0.5,-1.25,1.25].
# Colour: log scale of escape iteration (LogNorm vmin=1 vmax=999);
#         in-set points (count==1000) -> NaN -> cmap.set_bad("black").
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from llm_tools import check_figure

N = 2000
data = np.fromfile("mandel_2000.bin", dtype=np.uint16).reshape((N, N)).astype(np.float64)
print("data shape:", data.shape, "dtype:", data.dtype)
d = data.copy()
d[d >= 1000] = np.nan          # never escaped (in set) -> black
cmap = plt.get_cmap("inferno").copy()
cmap.set_bad("black")
ext = [-2.0, 0.5, -1.25, 1.25]
norm = LogNorm(vmin=1, vmax=999)

# --- main PNG: exactly 2000x2000 pixels (1 data pixel = 1 png pixel) ---
fig = plt.figure(figsize=(20, 20), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(d, extent=ext, origin="upper", cmap=cmap, norm=norm,
          interpolation="nearest", aspect="equal")
ax.set_axis_off()
issues = check_figure(fig)
print("check_figure(main):", issues)
fig.savefig("mandelbrot_2000.png")
plt.close(fig)

# --- annotated version (readable): colourbar + labels ---
fig, ax = plt.subplots(figsize=(8, 8.6), dpi=100, constrained_layout=True)
im = ax.imshow(d, extent=ext, origin="upper", cmap=cmap, norm=norm,
               interpolation="nearest", aspect="equal")
ax.set_xlabel("Re(c)")
ax.set_ylabel("Im(c)")
ax.set_title("Mandelbrot set: escape iteration (log scale); black = in set")
fig.colorbar(im, ax=ax, label="escape iteration: first t with |z|^2 > 4")
issues = check_figure(fig)
print("check_figure(annotated):", issues)
fig.savefig("mandelbrot_annotated.png")
plt.close(fig)

# --- small preview (<=600 px) for viewing ---
fig = plt.figure(figsize=(5, 5), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(d, extent=ext, origin="upper", cmap=cmap, norm=norm,
          interpolation="nearest", aspect="equal")
ax.set_axis_off()
issues = check_figure(fig)
print("check_figure(preview):", issues)
fig.savefig("mandel_preview.png")
plt.close(fig)
print("saved: mandelbrot_2000.png, mandelbrot_annotated.png, mandel_preview.png")
