"""plot.py -- pictures from counts.bin (NumPy + matplotlib/Pillow)."""
import numpy as np
import matplotlib
from matplotlib import cm
from PIL import Image

ROWS = 2000
COLS = 2000
PREVIEW = 600
MAX_COUNT = 1000        # largest count the Julia program can produce


def load_counts():
    with open("counts.bin", "rb") as fh:
        raw = fh.read()
    if len(raw) != ROWS * COLS * 2:
        raise ValueError("counts.bin has %d bytes, expected %d" % (len(raw), ROWS * COLS * 2))
    counts = np.frombuffer(raw, dtype="<u2").reshape(ROWS, COLS)  # row 0 first
    return counts


def turbo_cmap():
    """turbo colormap, works with old and new matplotlib."""
    if hasattr(cm, "get_cmap"):
        return cm.get_cmap("turbo")
    return matplotlib.colormaps["turbo"]


def make_image(counts):
    # logarithmic scale so that counts 3, 10, 30, 100 are clearly different colours
    hi = np.log(MAX_COUNT)
    val = np.zeros(counts.shape, dtype=np.float64)
    outside = counts > 0
    val[outside] = np.log(counts[outside].astype(np.float64)) / hi
    val = np.clip(val, 0.0, 1.0)
    lut = (turbo_cmap()(np.linspace(0.0, 1.0, 256))[:, :3] * 255.0 + 0.5).astype(np.uint8)
    idx = np.clip((val * 255.0 + 0.5).astype(np.int32), 0, 255).astype(np.uint8)
    img = lut[idx]
    img[counts == 0] = 0                      # points of the set are black
    return img


def main():
    counts = load_counts()
    img = make_image(counts)
    assert img.shape == (ROWS, COLS, 3) and img.dtype == np.uint8

    Image.fromarray(img).save("mandelbrot.png")
    small = Image.fromarray(img).resize((PREVIEW, PREVIEW), Image.BOX)
    small.save("preview.png")

    inside = int(np.count_nonzero(counts == 0))
    print("in-set points = %d, area = %.4f" % (inside, 6.25 * inside / counts.size))
    for c in (3, 10, 30, 100):
        v = np.log(c) / np.log(MAX_COUNT)
        col = turbo_cmap()(v)[:3]
        print("count %3d -> rgb %s" % (c, tuple(round(float(t) * 255) for t in col)))
    print("wrote mandelbrot.png (2000x2000) and preview.png (600x600)")


if __name__ == "__main__":
    main()