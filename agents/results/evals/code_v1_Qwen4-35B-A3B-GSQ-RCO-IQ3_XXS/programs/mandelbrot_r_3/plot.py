#!/usr/bin/env python3
"""Turn counts.bin into mandelbrot.png (2000x2000) and preview.png (600x600)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
from PIL import Image

NR, NC = 2000, 2000

counts = np.fromfile("counts.bin", dtype="<u2")
if counts.size != NR * NC:
    raise SystemExit("counts.bin has %d values, expected %d" % (counts.size, NR * NC))
counts = counts.reshape(NR, NC)          # row 0 first -> top of the picture

img = np.zeros((NR, NC, 3), dtype=np.uint8)   # set members are black
mask = counts > 0
# Logarithmic scale so that counts 3, 10, 30, 100 get clearly different colours.
lc = np.log(counts[mask].astype(np.float64))
norm = (lc - lc.min()) / (lc.max() - lc.min())
cmap = matplotlib.colormaps["hsv"]
colors = (cmap(norm)[:, :3] * 255).astype(np.uint8)
img[mask] = colors

Image.fromarray(img).save("mandelbrot.png")
Image.fromarray(img).resize((600, 600), Image.LANCZOS).save("preview.png")

lo, hi = lc.min(), lc.max()
for c in (3, 10, 30, 100):
    rgba = cmap(float((np.log(c) - lo) / (hi - lo)))
    print("count %4d -> RGB %s" % (c, tuple(int(round(v * 255)) for v in rgba[:3])))
print("wrote mandelbrot.png and preview.png")