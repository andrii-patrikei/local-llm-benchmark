import numpy as np
from PIL import Image

N = 2000
counts = np.fromfile("counts.bin", dtype="<u2").reshape((N, N))
assert counts.size == N * N, counts.size

# Logarithmic scale: t = log(count) / log(1000) in [0, 1] for count >= 1.
# Counts 3, 10, 30, 100 map to ~0.16, 0.33, 0.49, 0.66 -> clearly different.
from matplotlib import colormaps
cmap = colormaps["turbo"]
t = np.zeros((N, N), dtype=np.float64)
mask = counts > 0
t[mask] = np.log(counts[mask].astype(np.float64)) / np.log(1000.0)
# cmap expects [0,1]; use RGBA then convert to RGB
rgba = cmap(t)  # shape (N, N, 4)
rgb = (rgba[..., :3] * 255).astype(np.uint8)
rgb[counts == 0] = (0, 0, 0)  # set points are black

Image.fromarray(rgb).save("mandelbrot.png")
Image.fromarray(rgb).resize((600, 600), resample=Image.NEAREST).save("preview.png")
print("wrote mandelbrot.png and preview.png")
