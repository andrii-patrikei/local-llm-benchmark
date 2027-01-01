from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# The view contains the whole set and all of the supplied centres.
X_MIN, X_MAX = -2.1, 0.6
Y_MIN, Y_MAX = -1.35, 1.35
GRID_SIZE = 1200
MAX_ITER = 80


def escape_time_simple(x, y, max_iter=MAX_ITER):
    """Plain-loop reference: return the first iteration with |z| > 2."""
    result = np.full((len(y), len(x)), max_iter, dtype=np.int16)
    for row, imaginary in enumerate(y):
        for col, real in enumerate(x):
            c = complex(real, imaginary)
            z = 0j
            for iteration in range(1, max_iter + 1):
                z = z * z + c
                if abs(z) > 2:
                    result[row, col] = iteration
                    break
    return result


def escape_time_grid(x, y, max_iter=MAX_ITER):
    """Vectorized escape-time calculation, retaining one integer per cell."""
    c = x[None, :] + 1j * y[:, None]
    z = np.zeros(c.shape, dtype=np.complex128)
    result = np.full(c.shape, max_iter, dtype=np.int16)
    active = np.ones(c.shape, dtype=bool)

    for iteration in range(1, max_iter + 1):
        indices = np.flatnonzero(active.ravel())
        if indices.size == 0:
            break
        z_flat = z.ravel()
        c_flat = c.ravel()
        z_flat[indices] = z_flat[indices] * z_flat[indices] + c_flat[indices]
        escaped = np.abs(z_flat[indices]) > 2.0
        escaped_indices = indices[escaped]
        result.ravel()[escaped_indices] = iteration
        active.ravel()[escaped_indices] = False
    return result


def main():
    folder = Path(__file__).resolve().parent
    centres = np.loadtxt(folder / "centres.csv", delimiter=",", skiprows=1)
    if centres.shape != (16365, 2):
        raise ValueError(f"Expected 16365 centres, got {centres.shape}")

    # Cell-centre coordinates make the numeric grid and its extent agree.
    dx = (X_MAX - X_MIN) / GRID_SIZE
    dy = (Y_MAX - Y_MIN) / GRID_SIZE
    x = X_MIN + (np.arange(GRID_SIZE) + 0.5) * dx
    y = Y_MIN + (np.arange(GRID_SIZE) + 0.5) * dy
    escape = escape_time_grid(x, y)

    # Light exterior, progressively darker near and inside the set.
    cmap = LinearSegmentedColormap.from_list(
        "quiet_mandelbrot",
        ["#f8f5ec", "#e4eeea", "#b7d0cb", "#739a9d", "#365b6d", "#172b3a"],
    )

    fig = plt.figure(figsize=(10.5, 10.5), dpi=100, facecolor="#f8f5ec")
    ax = fig.add_subplot(111)
    image = ax.imshow(
        escape,
        extent=(X_MIN, X_MAX, Y_MIN, Y_MAX),
        origin="lower",
        aspect="equal",
        interpolation="nearest",
        cmap=cmap,
        vmin=0,
        vmax=MAX_ITER,
    )
    ax.scatter(
        centres[:, 0],
        centres[:, 1],
        s=2.0,
        c="#e76f51",
        alpha=0.9,
        linewidths=0,
        rasterized=False,
    )
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Period 15 centres of the Mandelbrot set", fontsize=17, pad=14)
    ax.set_xlabel("Real part", fontsize=13)
    ax.set_ylabel("Imaginary part", fontsize=13)
    ax.tick_params(labelsize=10, colors="#263746")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("#526b73")

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Escape time (iterations)", fontsize=12)
    colorbar.ax.tick_params(labelsize=10)
    colorbar.outline.set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.08, top=0.91)
    from llm_tools import check_figure
    check_figure(fig)
    fig.savefig(folder / "centres.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
