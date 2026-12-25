import numpy as np
from matplotlib import cm
from PIL import Image


def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    if counts.size != 2000 * 2000:
        raise SystemExit(f"counts.bin has {counts.size} entries, expected 4000000")
    grid = counts.reshape((2000, 2000))

    # Logarithmic scale: s = log(count) / log(1000), so counts
    # 3, 10, 30 and 100 land at clearly different colours.
    s = np.zeros(grid.shape, dtype=np.float64)
    mask = grid > 0
    s[mask] = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
    rgba = cm.turbo(np.clip(s, 0.0, 1.0))
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    rgb[~mask] = 0  # points of the set are black

    Image.fromarray(rgb).save("mandelbrot.png")
    Image.fromarray(rgb).resize((600, 600), Image.BOX).save("preview.png")


if __name__ == "__main__":
    main()
