import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == 2000 * 2000, counts.size
grid = counts.reshape((2000, 2000))  # row 0 first = top row

# Logarithmic colour scale: v = log(count) / log(1000), so counts 3, 10, 30,
# 100 map to clearly different colours. Set members (count 0) stay black.
rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
mask = grid > 0
v = np.zeros(grid.shape, dtype=np.float64)
v[mask] = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
colours = cm.turbo(v)  # (2000, 2000, 4) floats in [0, 1]
rgb[mask] = (colours[mask, :3] * 255).astype(np.uint8)

plt.imsave("mandelbrot.png", rgb)

# Preview: 600 x 600 by nearest-neighbour sampling of the same picture.
rows = np.linspace(0, 1999, 600).astype(int)
cols = np.linspace(0, 1999, 600).astype(int)
preview = rgb[np.ix_(rows, cols)]
plt.imsave("preview.png", preview)
print("wrote mandelbrot.png and preview.png")
