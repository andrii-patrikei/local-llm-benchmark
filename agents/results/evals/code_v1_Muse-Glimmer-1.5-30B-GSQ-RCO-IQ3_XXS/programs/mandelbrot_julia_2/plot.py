import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    assert counts.size == 2000 * 2000, counts.size
    grid = counts.reshape((2000, 2000))  # row 0 first, row-major
    # Logarithmic scale: t = log(n)/log(1000) for n>0; 0 -> black.
    t = np.zeros(grid.shape, dtype=np.float64)
    nz = grid > 0
    t[nz] = np.log(grid[nz].astype(np.float64)) / np.log(1000.0)
    cmap = matplotlib.colormaps["turbo"]
    rgba = cmap(t)  # (2000,2000,4) float in [0,1]
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    rgb[~nz] = 0  # set black
    Image.fromarray(rgb, mode="RGB").save("mandelbrot.png")
    preview = Image.fromarray(rgb, mode="RGB").resize((600, 600), Image.NEAREST)
    preview.save("preview.png")

if __name__ == "__main__":
    main()
