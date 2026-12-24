#!/usr/bin/env python3
"""plot.py -- pictures made from counts.bin (written by mandelbrot.jl).

mandelbrot.png : 2000 x 2000 pixels, one pixel per grid point, row 0 on top,
                 no axes, no title, no border.  Points of the set (count 0) are
                 black, the others are coloured by log10(count), so the counts
                 3, 10, 30 and 100 get clearly different colours.
preview.png    : the same picture at 600 x 600 pixels.
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

ROWS = 2000
COLS = 2000
PREVIEW = 600
COUNTS_FILE = "counts.bin"
PNG_MAIN = "mandelbrot.png"
PNG_PREVIEW = "preview.png"
LOG_MAX = 3.0          # log10(1000): the largest possible count

# llm_tools exists in the development folder but not in the test folder.
try:
    from llm_tools import check_figure
except Exception:                                   # pragma: no cover
    check_figure = None


def load_counts(path=COUNTS_FILE):
    """4,000,000 little endian uint16 counts, row after row, row 0 first."""
    if not os.path.exists(path):
        sys.exit("missing %s -- run mandelbrot.jl first" % path)
    raw = np.fromfile(path, dtype="<u2")
    if raw.size != ROWS * COLS:
        sys.exit("%s has %d counts, expected %d" % (path, raw.size, ROWS * COLS))
    return raw.reshape(ROWS, COLS)          # row-major: [i, j] = row i, col j


def colour_image(counts):
    """RGB uint8 picture: set = black, others = viridis(log10(count)/3).

    A 256 entry lookup table keeps the memory small and the colours cheap.
    """
    logc = np.log10(np.maximum(counts.astype(np.float64), 1.0))
    norm = np.clip(logc / LOG_MAX, 0.0, 1.0)
    try:
        cmap = matplotlib.colormaps["viridis"]
    except Exception:                                   # pragma: no cover
        cmap = plt.get_cmap("viridis")
    lut = (np.asarray(cmap(np.linspace(0.0, 1.0, 256)))[:, :3] * 255.0 + 0.5).astype(np.uint8)
    idx = np.clip((norm * 255.0 + 0.5).astype(np.int32), 0, 255).astype(np.uint8)
    rgb = lut[idx]
    rgb[counts == 0] = 0                      # the set itself is black
    return rgb


def check_colour_spacing(counts):
    """The counts 3, 10, 30, 100 must have clearly different colours."""
    rgb = colour_image(counts)
    picks = [3, 10, 30, 100]
    cols = {n: rgb[int(np.argwhere(counts == n)[0, 0])] for n in picks
            if np.any(counts == n)}
    for a in cols:
        for b in cols:
            if a < b:
                d = float(np.linalg.norm(cols[a].astype(float) - cols[b].astype(float)))
                print("  count %3d vs %3d : rgb distance %.1f" % (a, b, d))
                if d < 40.0:
                    sys.exit("colours of counts %d and %d are too close" % (a, b))


def png_size(path):
    """Size of a PNG without loading the whole image."""
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def fix_png(path, width, height):
    """Make sure path is a width x height PNG in RGB mode."""
    from PIL import Image
    if png_size(path) != (width, height):
        raise SystemExit("%s was written with the wrong size" % path)
    im = Image.open(path)
    if im.mode != "RGB":
        im.convert("RGB").save(path)
    im = Image.open(path)
    if im.size != (width, height) or im.mode != "RGB":
        raise SystemExit("%s: bad picture %s %s" % (path, im.size, im.mode))
    return im.size


def save_png(path, rgb, width, height):
    """Save rgb (H, W, 3) uint8 as a width x height PNG, no axes or border."""
    fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    if check_figure is not None:
        check_figure(fig)
    fig.savefig(path, dpi=100, facecolor="black")
    plt.close(fig)
    return fix_png(path, width, height)


def main():
    counts = load_counts()
    inside = int(np.count_nonzero(counts == 0))
    print("counts: %d points, %d inside the set, max count %d"
          % (counts.size, inside, int(counts.max())))
    check_colour_spacing(counts)

    rgb = colour_image(counts)
    size = save_png(PNG_MAIN, rgb, ROWS, COLS)
    print("%s: %s" % (PNG_MAIN, size))

    # preview: average down to 600 x 600 so the fine structure stays visible
    from PIL import Image
    prev = np.asarray(Image.fromarray(rgb).resize((PREVIEW, PREVIEW),
                                                 Image.Resampling.BOX))
    fig = plt.figure(figsize=(PREVIEW / 100.0, PREVIEW / 100.0), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(prev, interpolation="nearest")
    ax.set_axis_off()
    if check_figure is not None:
        check_figure(fig)
    fig.savefig(PNG_PREVIEW, dpi=100, facecolor="black")
    plt.close(fig)
    print("%s: %s" % (PNG_PREVIEW, fix_png(PNG_PREVIEW, PREVIEW, PREVIEW)))


if __name__ == "__main__":
    main()