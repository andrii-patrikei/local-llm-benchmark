import numpy as np
import matplotlib
from PIL import Image

counts = np.fromfile("counts.bin", dtype=np.uint16)
assert counts.size == 2000 * 2000, f"unexpected size {counts.size}"
grid = counts.reshape((2000, 2000))  # row 0 first, row 0 at top

# Logarithmic colour scale for escaped points: v in [0,1] via log(count)/log(1000)
# so 3, 10, 30, 100 map to clearly different colours.
cmap = matplotlib.colormaps["turbo"]
rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
mask = grid > 0
v = np.zeros(grid.shape, dtype=np.float64)
v[mask] = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
# turbo expects 0..1; clip
v = np.clip(v, 0.0, 1.0)
colours = cmap(v[mask])  # (N,4) rgba
rgb[mask] = (colours[:, :3] * 255.0).astype(np.uint8)
# set points stay black (already 0)

img = Image.fromarray(rgb, mode="RGB")
img.save("mandelbrot.png")
preview = img.resize((600, 600), Image.NEAREST)
preview.save("preview.png")
print("wrote mandelbrot.png and preview.png")
