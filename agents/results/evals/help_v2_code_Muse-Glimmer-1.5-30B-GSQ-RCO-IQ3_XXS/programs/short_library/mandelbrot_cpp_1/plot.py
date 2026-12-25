import numpy as np
from pathlib import Path
from PIL import Image

base = Path(__file__).resolve().parent
counts = np.fromfile(base / "counts.bin", dtype=np.uint16)
if counts.size != 2000 * 2000:
    raise ValueError(f"Expected 4000000 counts, got {counts.size}")
grid = counts.reshape((2000, 2000))

# Logarithmic colour scale for escape counts: log(1)=0, log(1000)=1.
# Counts 3, 10, 30, 100 map to about 0.16, 0.33, 0.50, 0.67.
# Use a hue sweep from blue (low) through green/yellow to red (high).
# Build RGB via HSV-like interpolation using matplotlib's hsv colormap
# would cycle; instead use a blue->cyan->green->yellow->red gradient.
t = np.zeros(grid.shape, dtype=np.float32)
mask = grid > 0
t[mask] = np.log(grid[mask].astype(np.float32)) / np.log(1000.0)
t = np.clip(t, 0.0, 1.0)

# Piecewise gradient: 0 -> blue, 0.5 -> green, 1 -> red.
img = np.empty((2000, 2000, 3), dtype=np.uint8)
r = np.where(t < 0.5, 0.0, 255.0 * (2.0 * t - 1.0))
g = np.where(t < 0.5, 255.0 * (2.0 * t), 255.0 * (2.0 - 2.0 * t))
b = np.where(t < 0.5, 255.0 * (1.0 - 2.0 * t), 0.0)
img[..., 0] = np.clip(np.rint(r), 0, 255).astype(np.uint8)
img[..., 1] = np.clip(np.rint(g), 0, 255).astype(np.uint8)
img[..., 2] = np.clip(np.rint(b), 0, 255).astype(np.uint8)
img[~mask] = (0, 0, 0)

Image.fromarray(img, mode="RGB").save(base / "mandelbrot.png")

# Preview: nearest-neighbour downscale to 600x600 (row 0 at top preserved).
Image.fromarray(img, mode="RGB").resize((600, 600), Image.NEAREST).save(base / "preview.png")
