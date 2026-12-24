import numpy as np
from PIL import Image
from matplotlib.colors import hsv_to_rgb

N = 2000
counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == N * N, f"expected {N*N} counts, got {counts.size}"
grid = counts.reshape((N, N))

# Logarithmic colour scale: hue increases with log(count).
# count 3 -> log scale ~0.18, 10 -> ~0.33, 30 -> ~0.49, 100 -> ~0.67,
# so they get clearly different hues. Set (count 0) stays black.
rgb = np.zeros((N, N, 3), dtype=np.float64)
mask = grid > 0
# Normalise log(count) by log(1000) so the range fills the hue wheel.
t = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
# Map t to hue in [0, 1); use full saturation / value for vivid colours.
hsv = np.stack([t, np.full_like(t, 0.9), np.full_like(t, 0.9)], axis=-1)
rgb[mask] = hsv_to_rgb(hsv)

img_array = (rgb * 255.0).astype(np.uint8)
# Set points are black (already zero).
img = Image.fromarray(img_array, mode="RGB")
img.save("mandelbrot.png")

# Preview: 600 x 600, downsampled from the full picture.
img.resize((600, 600), Image.BILINEAR).save("preview.png")
