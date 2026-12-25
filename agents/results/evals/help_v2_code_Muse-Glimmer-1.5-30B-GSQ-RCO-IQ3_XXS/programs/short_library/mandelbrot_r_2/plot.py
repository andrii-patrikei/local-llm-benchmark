import numpy as np
from PIL import Image
from matplotlib.colors import hsv_to_rgb

counts = np.fromfile("counts.bin", dtype="<u2")
assert counts.size == 2000 * 2000, f"expected 4000000 counts, got {counts.size}"
grid = counts.reshape((2000, 2000))  # row 0 first = top row

# Logarithmic colour scale: count -> t = log(count)/log(1000) in [0, 1].
# Hue runs blue (small counts) -> green -> yellow -> orange (large counts),
# so counts 3, 10, 30 and 100 get clearly different colours.
# Count 0 (in the set) is black.
rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
mask = grid > 0
t = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
hsv = np.stack([0.66 * (1.0 - t), np.ones_like(t), np.full_like(t, 0.95)], axis=1)
rgb[mask] = (hsv_to_rgb(hsv) * 255).astype(np.uint8)

Image.fromarray(rgb).save("mandelbrot.png")

# Preview: same picture downsampled to 600 x 600 (nearest neighbour).
preview = Image.fromarray(rgb).resize((600, 600), resample=Image.NEAREST)
preview.save("preview.png")
print("wrote mandelbrot.png and preview.png")
