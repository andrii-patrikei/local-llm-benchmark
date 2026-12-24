#!/usr/bin/env python3
"""Mandelbrot pictures from counts.bin.

mandelbrot.png : 2000 x 2000 pixels, one pixel per grid point, row 0 on top.
                 points of the set (count 0) are black, the others are coloured
                 by their count on a logarithmic scale.
preview.png    : the same picture at 600 x 600 pixels.
No axes, no title, no border.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

NROW = 2000
NCOL = 2000
MAXIT = 1000


def load_counts(path="counts.bin"):
    """4,000,000 unsigned 16-bit little-endian counts, row after row."""
    data = np.fromfile(path, dtype="<u2")
    if data.size != NROW * NCOL:
        raise SystemExit("counts.bin holds %d counts, expected %d"
                         % (data.size, NROW * NCOL))
    return data.reshape(NROW, NCOL)          # row 0 first = top of the picture


def colour_image(counts):
    """Black for the set, log-scale colour for the escape counts."""
    img = np.zeros((NROW, NCOL, 3), dtype=np.uint8)   # count 0 -> black
    outside = counts > 0
    c = counts[outside].astype(np.float64)
    t = np.clip(np.log(c) / np.log(MAXIT), 0.0, 1.0)  # log scale
    rgb = plt.get_cmap("viridis")(t)
    img[outside] = (rgb[:, :3] * 255.0).astype(np.uint8)
    return img


def main():
    counts = load_counts()
    img = colour_image(counts)

    Image.fromarray(img).save("mandelbrot.png")           # exactly 2000 x 2000
    Image.fromarray(img).resize((600, 600), Image.LANCZOS).save("preview.png")

    big = Image.open("mandelbrot.png")
    small = Image.open("preview.png")
    print("mandelbrot.png %d x %d, preview.png %d x %d"
          % (big.size[0], big.size[1], small.size[0], small.size[1]))
    print("set share %.6f -> area %.6f"
          % ((counts == 0).mean(), (counts == 0).mean() * 6.25))
    # the four reference counts really do get different colours
    lut = plt.get_cmap("viridis")(np.log(np.array([3, 10, 30, 100], float)) / np.log(MAXIT))
    print("colours of counts 3, 10, 30, 100:",
          [(round(a, 2), round(b, 2), round(c, 2)) for a, b, c in lut[:, :3]])


if __name__ == "__main__":
    main()