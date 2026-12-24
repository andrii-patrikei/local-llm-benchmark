"""Draw the Mandelbrot picture from counts.bin.

mandelbrot.png : 2000 x 2000 pixels, one pixel per grid point, row 0 at the top.
                 Points of the set (count 0) are black, all other points are
                 coloured by their count on a logarithmic scale, so that the
                 counts 3, 10, 30 and 100 get clearly different colours.
preview.png    : the same picture at 600 x 600 pixels.
Neither picture has axes, a title or a border.
"""

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
from matplotlib import cm

SIDE = 2000          # rows and columns of the grid
PREVIEW = 600        # size of the small picture
MAX_COUNT = 1000     # the largest count the program can produce


def load_counts(path="counts.bin"):
    """The 4,000,000 counts as little-endian uint16, row 0 first."""
    with open(path, "rb") as handle:
        raw = handle.read()
    wanted = SIDE * SIDE * 2
    if len(raw) != wanted:
        raise SystemExit("%s: expected %d bytes, found %d" % (path, wanted, len(raw)))
    return np.frombuffer(raw, dtype="<u2").reshape(SIDE, SIDE)


def colourise(counts):
    """Counts -> RGB. Logarithmic scale, the set stays black."""
    flat = counts.reshape(-1)
    inside = flat == 0
    outside = ~inside
    # count 1 -> 0.0 ... count 1000 -> 1.0, in between logarithmically
    scaled = np.zeros(flat.size, dtype=np.float64)
    scaled[outside] = np.log(flat[outside].astype(np.float64)) / np.log(MAX_COUNT)
    rgb = np.asarray(cm.turbo(scaled))[:, :3]     # the colormap adds alpha
    rgb = np.rint(rgb * 255.0).astype(np.uint8)
    rgb[inside] = 0                     # black for the points of the set
    return rgb.reshape(SIDE, SIDE, 3)


def main():
    counts = load_counts()
    image = Image.fromarray(colourise(counts), "RGB")
    image.save("mandelbrot.png")

    preview = image.resize((PREVIEW, PREVIEW), Image.LANCZOS)
    preview.save("preview.png")

    in_set = int(np.count_nonzero(counts == 0))
    print("mandelbrot.png %s, preview.png %dx%d, in the set: %d (%.4f)"
          % (image.size, PREVIEW, PREVIEW, in_set, in_set / (SIDE * SIDE) * 6.25))


if __name__ == "__main__":
    main()
