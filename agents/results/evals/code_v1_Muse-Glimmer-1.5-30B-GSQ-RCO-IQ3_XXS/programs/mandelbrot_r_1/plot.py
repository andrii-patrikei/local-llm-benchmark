import numpy as np
from PIL import Image

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == 2000 * 2000, f"expected 4000000 counts, got {counts.size}"
grid = counts.reshape((2000, 2000))  # row 0 first

rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
mask = grid > 0
# Logarithmic colour scale: t = log(count)/log(1000), hue from blue (t=0)
# to red (t=1), so counts 3, 10, 30, 100 are clearly different.
t = np.zeros(grid.shape, dtype=np.float64)
t[mask] = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
t = np.clip(t, 0.0, 1.0)
hue = 0.66 * (1.0 - t)  # 0.66 = blue, 0.0 = red
# HSV -> RGB (vectorised, saturation and value = 1)
h = np.mod(hue * 6.0, 6.0)
x = 1.0 - np.abs(np.mod(h, 2.0) - 1.0)
r = np.where(h < 1, 1.0, np.where(h < 2, x, np.where(h < 3, 0.0, np.where(h < 4, 0.0, np.where(h < 5, x, 1.0)))))
g = np.where(h < 1, x, np.where(h < 2, 1.0, np.where(h < 3, 1.0, np.where(h < 4, x, np.where(h < 5, 0.0, 0.0)))))
b = np.where(h < 1, 0.0, np.where(h < 2, 0.0, np.where(h < 3, x, np.where(h < 4, 1.0, np.where(h < 5, 1.0, x)))))
rgb[mask, 0] = np.round(r[mask] * 255).astype(np.uint8)
rgb[mask, 1] = np.round(g[mask] * 255).astype(np.uint8)
rgb[mask, 2] = np.round(b[mask] * 255).astype(np.uint8)
# Points of the set (count 0) stay black (already zero).

Image.fromarray(rgb, mode="RGB").save("mandelbrot.png")
Image.fromarray(rgb, mode="RGB").resize((600, 600), resample=Image.LANCZOS).save("preview.png")
print("Wrote mandelbrot.png (2000x2000) and preview.png (600x600)")
