import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


class SqrtLogNorm(Normalize):
    """Monotonic norm that stretches the crowded low escape counts.

    t = sqrt( log(v / vmin) / log(vmax / vmin) )

    This is strictly increasing in v, so a larger count never
    returns to the colour of a smaller one.  The square root
    gives the bulk of the counts (404--~700) a much wider
    share of the colour scale than a plain log scale would,
    while counts up to 20000 remain clearly separated.
    """

    def __init__(self, vmin=0.0, vmax=1.0, exponent=0.5):
        super().__init__(vmin=vmin, vmax=vmax)
        self.exponent = float(exponent)

    def __call__(self, value, clip=False):
        # Preserve the mask so masked (interior) cells still get
        # the cmap's bad colour instead of the vmin colour.
        # np.asarray would drop the mask; restore it afterwards.
        is_masked = np.ma.is_masked(value)
        mask = np.ma.getmaskarray(value) if is_masked else np.ma.nomask
        arr = np.asarray(value, dtype=np.float64)
        # Guard the logarithm for values at or below vmin.
        safe = np.where(arr <= self.vmin, self.vmin, arr)
        log_ratio = np.log(safe / self.vmin) / np.log(self.vmax / self.vmin)
        result = np.power(np.maximum(log_ratio, 0.0), self.exponent)
        if clip:
            result = np.clip(result, 0.0, 1.0)
        if arr.ndim == 0:
            return float(result)
        if is_masked:
            return np.ma.array(result, mask=mask, copy=False)
        return result

    def inverse(self, value):
        t = np.asarray(value, dtype=np.float64)
        log_ratio = np.power(np.clip(t, 0.0, 1.0), 1.0 / self.exponent)
        result = self.vmin * np.power(self.vmax / self.vmin, log_ratio)
        if np.ndim(result) == 0:
            return float(result)
        return result


def main():
    # Load data from the same folder as this script.
    data = np.load("ship.npy")  # rows i, columns j; 1200 x 1800
    assert data.shape == (1200, 1800)

    # Positive escape counts only (0 = interior, not escaped).
    positive = data[data > 0]
    vmin = float(positive.min())   # 404
    vmax = float(positive.max())   # 20000

    # Mask the interior so it gets its own colour (black), which
    # no positive count maps to.  Viridis starts at a dark purple,
    # not black, and black is darker than every count colour,
    # preserving the monotonic brightness order.
    masked = np.ma.masked_where(data == 0, data)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("black")  # interior colour

    # Coordinates: cell centre of column j is x = (j - 900) / 900,
    # cell centre of row i is y = (i - 600) / 900.
    # imshow extent gives cell edges: half a cell beyond the
    # outermost centres, so every cell centre lies exactly as above.
    dx = 1.0 / 900.0
    left = (0 - 900) / 900.0 - 0.5 * dx
    right = (1799 - 900) / 900.0 + 0.5 * dx
    bottom = (0 - 600) / 900.0 - 0.5 * dx
    top = (1199 - 600) / 900.0 + 0.5 * dx

    fig, ax = plt.subplots(figsize=(11.5, 7.9), dpi=100)
    fig.subplots_adjust(left=0.085, right=0.86, bottom=0.13, top=0.89)

    im = ax.imshow(
        masked,
        origin="lower",          # row 0 is at the bottom; y increases upwards
        extent=[left, right, bottom, top],
        interpolation="nearest",  # one colour per cell, no blending
        cmap=cmap,
        norm=SqrtLogNorm(vmin=vmin, vmax=vmax),
        aspect="equal",          # one unit equally long on both axes
    )

    ax.set_title("Burning Ship fractal: a very deep zoom", fontsize=16, pad=12)
    ax.set_xlabel(r"$x$ distance from the centre (in units of $10^{-31}$)",
                  fontsize=12)
    ax.set_ylabel(r"$y$ distance from the centre (in units of $10^{-31}$)",
                  fontsize=12)

    # Real coordinates on the axes, at the cell-centre scale.
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-2.0 / 3.0, -0.5, 0.0, 0.5, 2.0 / 3.0])
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)

    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cbar.set_label("Escape count (iterations)", fontsize=12)
    cbar.set_ticks([404, 450, 500, 550, 600, 700, 800, 1000,
                    2000, 5000, 10000, 20000])

    fig.text(0.5, 0.045,
             "Black: the interior — points that do not escape (count 0).",
             ha="center", fontsize=10, color="#333333")

    fig.savefig("ship.png")
    print(f"saved ship.png  vmin={vmin} vmax={vmax} "
          f"extent=({left}, {right}, {bottom}, {top})")


if __name__ == "__main__":
    main()
