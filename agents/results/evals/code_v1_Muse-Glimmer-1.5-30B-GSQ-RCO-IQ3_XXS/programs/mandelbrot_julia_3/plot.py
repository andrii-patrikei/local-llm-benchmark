import numpy as np
from matplotlib import cm
from PIL import Image

H, W = 2000, 2000

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == H * W, counts.size
grid = counts.reshape((H, W))  # row 0 first, top row

# Logarithmic colour scale for escaping points; set points are black.
# t in [0,1] via log(count)/log(1000); counts 3,10,30,100 map to
# clearly separated positions on the colormap.
t = np.log(np.maximum(grid, 1).astype(np.float64)) / np.log(1000.0)
t = np.clip(t, 0.0, 1.0)
rgba = cm.turbo(t)  # (H, W, 4) float
rgb = (rgba[..., :3] * 255).astype(np.uint8)
rgb[grid == 0] = (0, 0, 0)

img = Image.fromarray(rgb)
img.save("mandelbrot.png")

preview = img.resize((600, 600), Image.BOX)
preview.save("preview.png")
print("wrote mandelbrot.png and preview.png")
