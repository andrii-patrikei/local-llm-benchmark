import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Read counts.bin: unsigned 16-bit little endian, row after row, row 0 first.
counts = np.fromfile("counts.bin", dtype="<u2").reshape((2000, 2000))

# Logarithmic colour scale: v = log10(count) / 3 (max count 1000 -> 1).
# Counts 3, 10, 30, 100 map to ~0.16, 0.33, 0.49, 0.67 -> clearly distinct.
cmap = plt.get_cmap("turbo")
img = np.zeros((2000, 2000, 3), dtype=np.uint8)
mask = counts > 0
v = np.zeros((2000, 2000), dtype=float)
v[mask] = np.log10(counts[mask].astype(float)) / 3.0
rgba = cmap(np.clip(v, 0.0, 1.0))  # shape (2000, 2000, 4), float 0..1
img[mask] = (rgba[mask][..., :3] * 255.0).astype(np.uint8)
# Points of the set (count 0) stay black (already 0).

Image.fromarray(img, mode="RGB").save("mandelbrot.png")

# Preview: 600 x 600 by nearest-neighbour sampling (preserves the set).
idx = (np.arange(600) * 2000) // 600
preview = img[idx][:, idx]
Image.fromarray(preview, mode="RGB").save("preview.png")
