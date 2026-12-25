import numpy as np
import matplotlib
from matplotlib import cm
from PIL import Image


def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    if counts.size != 2000 * 2000:
        raise SystemExit(f"unexpected counts size: {counts.size}")
    grid = counts.reshape((2000, 2000))

    # Logarithmic scale: t = log10(count) / log10(1000), so counts
    # 3, 10, 30, 100 map to clearly different positions.
    t = np.zeros(grid.shape, dtype=np.float64)
    mask = grid > 0
    t[mask] = np.log10(grid[mask].astype(np.float64)) / 3.0

    rgba = cm.turbo(t)  # values in [0,1], shape (..., 4)
    rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    rgb[grid == 0] = (0, 0, 0)  # set points are black

    Image.fromarray(rgb, "RGB").save("mandelbrot.png")

    preview = Image.fromarray(rgb, "RGB").resize((600, 600), Image.BOX)
    preview.save("preview.png")


if __name__ == "__main__":
    main()
