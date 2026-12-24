import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == 2000 * 2000, counts.size
grid = counts.reshape((2000, 2000))  # row 0 first = top

# Logarithmic colour scale for counts >= 1: hue = log(count)/log(1000).
# Counts 3, 10, 30, 100 then map to clearly different hues.
hsv = np.zeros((2000, 2000, 3), dtype=np.float64)
mask = grid > 0
hsv[..., 0] = np.where(mask, np.log(np.where(mask, grid.astype(np.float64), 1.0)) / np.log(1000.0), 0.0)
hsv[..., 1] = mask.astype(np.float64)
hsv[..., 2] = mask.astype(np.float64)
rgb = hsv_to_rgb(hsv)  # values in [0, 1], shape (2000, 2000, 3)
img = (rgb * 255.0).astype(np.uint8)
# Points of the set (count 0) are black; hsv_to_rgb of (0,0,0) is already black,
# but enforce explicitly.
img[~mask] = 0

Image.fromarray(img).save("mandelbrot.png")
Image.fromarray(img).resize((600, 600), Image.NEAREST).save("preview.png")
print("wrote mandelbrot.png and preview.png")
