"""plot.py: counts.bin -> mandelbrot.png (2000x2000) and preview.png (600x600)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

NC = 2000          # rows and columns of the grid
MAXIT = 1000       # counts run from 1 to 1000, 0 = point of the set


def load_counts(path="counts.bin"):
    data = np.fromfile(path, dtype="<u2")           # unsigned 16 bit, little endian
    if data.size != NC * NC:
        raise ValueError("counts.bin has %d values, expected %d" % (data.size, NC * NC))
    return data.reshape(NC, NC)                     # row 0 first, row 0 = top


def colour_image(counts):
    """Black where the point is in the set, otherwise a logarithmic colour scale."""
    outside = counts != 0
    shade = np.zeros(counts.shape, dtype=np.float64)
    # logarithmic scale: log(count)/log(1000) in [0, 1]
    shade[outside] = np.log(counts[outside].astype(np.float64)) / np.log(float(MAXIT))
    np.clip(shade, 0.0, 1.0, out=shade)
    cmap = plt.get_cmap("turbo")
    coloured = (cmap(shade)[..., :3] * 255.0).astype(np.uint8)
    rgb = np.zeros(counts.shape + (3,), dtype=np.uint8)
    rgb[outside] = coloured[outside]
    return rgb                                 # count 0 stays black


def main():
    counts = load_counts()
    inside = int(np.count_nonzero(counts == 0))
    print("points of the set: %d  ->  area = %.4f" % (inside, inside / (NC * NC) * 6.25))

    rgb = colour_image(counts)
    img = Image.fromarray(rgb, "RGB")
    img.save("mandelbrot.png")
    print("mandelbrot.png", img.size)

    prev = img.resize((600, 600), Image.LANCZOS)
    prev.save("preview.png")
    print("preview.png", prev.size)

    # sanity: counts 3, 10, 30, 100 must get clearly different colours
    for c in (3, 10, 30, 100):
        col = colour_image(np.array([[c]], dtype=np.uint16))[0, 0]
        print("count %3d -> colour %s" % (c, tuple(int(v) for v in col)))


if __name__ == "__main__":
    main()