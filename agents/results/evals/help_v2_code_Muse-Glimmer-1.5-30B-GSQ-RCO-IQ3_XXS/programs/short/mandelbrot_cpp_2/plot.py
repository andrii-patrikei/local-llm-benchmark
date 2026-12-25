import numpy as np
from PIL import Image
from matplotlib.colors import hsv_to_rgb

counts = np.fromfile("counts.bin", dtype=np.uint16)
if counts.size != 2000 * 2000:
    raise ValueError(f"counts.bin has {counts.size} entries, expected 4000000")
counts = counts.reshape((2000, 2000))

# Logarithmic colour scale: t = log(count)/log(1000).
t = np.zeros(counts.shape, dtype=np.float64)
mask = counts > 0
t[mask] = np.log(counts[mask].astype(np.float64)) / np.log(1000.0)
# Hue from blue (low count) through green/yellow to red (high count).
# Use a full hue sweep so 3, 10, 30 and 100 are clearly distinct.
hsv = np.zeros((2000, 2000, 3), dtype=np.float64)
hsv[..., 0] = 0.66 * (1.0 - t)  # 0.66 -> 0.0 as t goes 0 -> 1
hsv[..., 1] = 1.0
hsv[..., 2] = 1.0
rgb = hsv_to_rgb(hsv)
rgb[~mask] = (0.0, 0.0, 0.0)  # set members are black
img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")
img.save("mandelbrot.png")
img.resize((600, 600), Image.BOX).save("preview.png")
print("wrote mandelbrot.png and preview.png")
