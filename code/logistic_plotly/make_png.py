"""Static matplotlib preview of the bifurcation diagram + Lyapunov curve.

Run from the working-directory root (reads tmp/bif.npz).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from llm_tools import check_figure

d = np.load("tmp/bif.npz")
r_grid, kept, lam = d["r_grid"], d["kept"], d["lam"]

fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
xs = np.repeat(r_grid, kept.shape[1])
xy = np.column_stack([xs, kept.ravel()])
# Drop bit-identical duplicates (repeated iterates on stable cycles draw the
# same pixel thousands of times); the rendered picture is unchanged.
xy = np.unique(xy, axis=0)
print(f"scatter points: {kept.size} -> {xy.shape[0]} after removing exact duplicates")
ax.scatter(xy[:, 0], xy[:, 1], s=0.5, c="#2c7fb8", alpha=0.5,
           linewidths=0, rasterized=True)
ax.set_xlim(2.5, 4.0)
ax.set_ylim(0.0, 1.0)
ax.set_xlabel("r")
ax.set_ylabel("x")

ax2 = ax.twinx()
ax2.plot(r_grid, lam, color="#d62728", lw=0.8)
ax2.set_ylim(-1.6, 0.9)   # same display window as the HTML (clip [-1.5, 0.8])
ax2.set_ylabel("λ", color="#d62728")
ax2.axhline(0.0, color="gray", ls="--", lw=0.8)

fig.suptitle("Logistic map: bifurcation diagram (left) and λ(r) (right, dashed λ=0)",
             fontsize=10)

# check_figure's hidden-point test is O(n^2) in memory: 240k points would need
# ~858 GB. Run it on a decimated view of the SAME scatter (text/legend/edge
# checks are identical), then restore the full scatter before saving.
coll = fig.axes[0].collections[0]
full = coll.get_offsets()
sub = full[::32]
coll.set_offsets(sub)
problems = check_figure(fig)
print(f"check_figure problems (scatter decimated to {sub.shape[0]} of "
      f"{full.shape[0]} unique points for the O(n^2) point test):",
      problems if problems else "none")
coll.set_offsets(full)
fig.savefig("tmp/bif_preview.png", dpi=100)
print("saved tmp/bif_preview.png at 600x400 px")
