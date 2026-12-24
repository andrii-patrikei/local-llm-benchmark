import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == 2000 * 2000, f"expected 4000000 counts, got {counts.size}"
grid = counts.reshape((2000, 2000))

# Logarithmic colour scale for escaping points; set points are black.
# hue goes 0 -> 1 as log(count)/log(1000) increases, so counts 3, 10, 30, 100
# get clearly different hues.
rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
mask = grid != 0
# Work in float64 for the log scale.
log_frac = np.zeros(grid.shape, dtype=np.float64)
log_frac[mask] = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
# HSV: hue=log_frac, saturation=1, value=0.9 for vivid colours.
hsv = np.stack([log_frac, np.ones_like(log_frac), np.full_like(log_frac, 0.9)], axis=-1)
rgb_float = hsv_to_rgb(hsv)
rgb[mask] = (rgb_float[mask] * 255.0).astype(np.uint8)
# Points of the set (count 0) stay black (already zero).

img = Image.fromarray(rgb, mode="RGB")
img.save("mandelbrot.png")

preview = img.resize((600, 600), Image.NEAREST)
preview.save("preview.png")
