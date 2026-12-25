import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == 2000 * 2000, counts.size
grid = counts.reshape((2000, 2000))  # row 0 first, row 0 at the top

# Logarithmic colour scale: t = log10(count)/log10(1000), so counts
# 3, 10, 30, 100 map to clearly different colours.
with np.errstate(divide="ignore"):
    t = np.log10(grid.astype(np.float64)) / 3.0
t[grid == 0] = 0.0
rgb = plt.cm.turbo(t)  # shape (2000, 2000, 4), RGBA in [0, 1]
rgb = rgb[:, :, :3]
rgb[grid == 0] = 0.0  # points of the set are black
img = Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")
img.save("mandelbrot.png")

preview = img.resize((600, 600), Image.NEAREST)
preview.save("preview.png")
print("wrote mandelbrot.png and preview.png")
