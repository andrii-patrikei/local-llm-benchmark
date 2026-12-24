"""Draw the Mandelbrot picture from counts.bin."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = 2000
COLS = 2000
PREVIEW = 600


def load_counts(path="counts.bin"):
    raw = np.fromfile(path, dtype="<u2")  # little endian uint16
    if raw.size != ROWS * COLS:
        raise SystemExit("counts.bin has %d values, expected %d" % (raw.size, ROWS * COLS))
    return raw.reshape(ROWS, COLS)


def colour_image(counts):
    """Row 0 on top, points of the set black, the rest coloured by log(count)."""
    inside = counts == 0
    rgb = np.zeros((ROWS, COLS, 3), dtype=np.uint8)  # black = inside the set

    outside = ~inside
    logc = np.log10(counts[outside].astype(np.float64))  # counts 1..1000
    # A logarithmic scale puts counts 3, 10, 30 and 100 far apart.
    t = np.clip(0.02 + 0.93 * logc / 3.0, 0.0, 1.0)
    cmap = plt.get_cmap("turbo").resampled(4096)  # smooth, many distinct colours
    colours = np.round(cmap(t)[:, :3] * 255.0).astype(np.uint8)
    rgb[outside] = colours
    return rgb


def shrink(rgb, size):
    """Nearest neighbour downsample, row 0 stays on top."""
    idx = (np.arange(size) * ROWS) // size
    return rgb[idx][:, idx, :]


def save_png(rgb, name, size):
    inches = size / 200.0
    fig = plt.figure(figsize=(inches, inches), dpi=200)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(rgb)
    ax.axis("off")  # no axes, no ticks, no border
    fig.savefig(name, dpi=200, pad_inches=0.0)
    plt.close(fig)


def main():
    counts = load_counts()
    rgb = colour_image(counts)
    save_png(rgb, "mandelbrot.png", ROWS)
    save_png(shrink(rgb, PREVIEW), "preview.png", PREVIEW)
    print("wrote mandelbrot.png (%dx%d) and preview.png (%dx%d)" % (ROWS, ROWS, PREVIEW, PREVIEW))


if __name__ == "__main__":
    main()