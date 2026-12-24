#!/usr/bin/env python3
"""Picture of the Mandelbrot set from counts.bin.

mandelbrot.png : 2000 x 2000 pixels, one pixel per point, row 0 at the top.
                 Points of the set (count 0) are black, the others are coloured
                 by their count on a logarithmic scale, so the counts 3, 10, 30
                 and 100 get clearly different colours.
preview.png    : the same picture at 600 x 600 pixels.

No axes, no title, no border.
"""

import numpy as np
from matplotlib import colormaps
from PIL import Image

CMAP = colormaps["turbo"]

N = 2000
SMALL = 600
MAX_COUNT = 1000


def load_counts():
    data = np.fromfile("counts.bin", dtype="<u2")
    if data.size != N * N:
        raise SystemExit("counts.bin has %d values, expected %d" % (data.size, N * N))
    return data.reshape(N, N)


def colour_image(counts):
    """uint8 (N, N, 3) picture: set points black, others coloured by log(count)."""
    rgb = np.zeros((N, N, 3), dtype=np.uint8)
    inside = counts == 0
    outside = ~inside
    # logarithmic scale: count 1 -> 0.0, count 1000 -> 1.0
    t = np.log10(counts[outside].astype(np.float64)) / np.log10(MAX_COUNT)
    t = np.clip(t, 0.0, 1.0)
    colour = CMAP(t)                 # (M, 4) float 0..1
    rgb[outside] = (colour[:, :3] * 255.0).astype(np.uint8)
    return rgb


def main():
    counts = load_counts()
    rgb = colour_image(counts)
    Image.fromarray(rgb, "RGB").save("mandelbrot.png")

    # preview: same picture, 600 x 600 pixels
    Image.fromarray(rgb, "RGB").resize((SMALL, SMALL), Image.LANCZOS).save("preview.png")

    inside = int(np.count_nonzero(counts == 0))
    print("mandelbrot.png 2000 x 2000, preview.png %d x %d, %d points in the set"
          % (SMALL, SMALL, inside))
    for c in (3, 10, 30, 100):
        t = np.clip(np.log10(c) / np.log10(MAX_COUNT), 0.0, 1.0)
        col = (np.array(CMAP(t))[:3] * 255).astype(int)
        print("  count %4d -> colour %s" % (c, tuple(col)))


if __name__ == "__main__":
    main()