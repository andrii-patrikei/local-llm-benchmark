import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == 4_000_000, counts.size
grid = counts.reshape((2000, 2000))  # row 0 first, row 0 at the top

# Logarithmic colour scale for escaped points; black for the set (count 0).
t = np.zeros(grid.shape, dtype=np.float64)
mask = grid > 0
t[mask] = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
hsv = np.empty(grid.shape + (3,), dtype=np.float64)
hsv[..., 0] = 240.0 * (1.0 - t) / 360.0   # blue -> red as count grows
hsv[..., 1] = 1.0
hsv[..., 2] = 1.0
rgb = hsv_to_rgb(hsv)
rgb[~mask] = 0.0  # set points are black
img = (rgb * 255.0).astype(np.uint8)

Image.fromarray(img, mode="RGB").save("mandelbrot.png")
Image.fromarray(img, mode="RGB").resize((600, 600), Image.NEAREST).save("preview.png")
print("wrote mandelbrot.png and preview.png")
