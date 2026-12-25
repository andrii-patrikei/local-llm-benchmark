#!/usr/bin/env python3
"""Read counts.bin (uint16 LE, row 0 first) and write mandelbrot.png (2000x2000)
and preview.png (600x600), no axes/title/border."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    assert counts.size == 2000 * 2000, f"expected 4000000 counts, got {counts.size}"
    counts = counts.reshape((2000, 2000))  # row 0 first, top row

    # Colour scale: logarithmic in count. Set (count 0) -> black.
    # Use a fixed vmin/vmax so 3, 10, 30, 100 are clearly separated:
    # log10 spacing: 3->0.48, 10->1.0, 30->1.48, 100->2.0 on 0..3 scale.
    # Build an RGB image directly (matplotlib imshow with LogNorm and
    # a black override for zeros is equivalent, but explicit is safer).
    # Map count c>=1 to t = log10(c)/3 in [0,1]; colour = HSV-like ramp
    # from blue (low) through green/yellow to red/white (high) using
    # matplotlib's hsv colour wheel, then force count 0 to black.
    t = np.zeros(counts.shape, dtype=np.float64)
    nz = counts > 0
    t[nz] = np.log10(counts[nz].astype(np.float64)) / 3.0
    # hsv: hue from 0.66 (blue) down to 0.0 (red) as t increases.
    hue = 0.66 * (1.0 - t)
    # Convert HSV (h, s=1, v=1) to RGB with numpy (vectorised).
    h6 = hue * 6.0
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    r = np.choose(i, [1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    g = np.choose(i, [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    b = np.choose(i, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    # Adjust the rising/falling channel by f.
    r = np.where(i == 1, f, r)
    r = np.where(i == 4, f, r)
    g = np.where(i == 0, f, g)
    g = np.where(i == 2, 1.0 - f, g)
    b = np.where(i == 3, f, b)
    b = np.where(i == 5, 1.0 - f, b)
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~nz] = 0.0  # set points black

    # Full-size picture: one pixel per point, row 0 at top.
    fig = plt.figure(figsize=(20, 20), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb, interpolation="nearest", origin="upper")
    ax.axis("off")
    fig.savefig("mandelbrot.png", dpi=100)
    plt.close(fig)

    # Preview: 600x600 by nearest-neighbour downsampling of the same image.
    # 2000 -> 600: take every ~3.333rd pixel (indices round(k*2000/600)).
    idx = np.round(np.arange(600) * 2000 / 600).astype(int)
    idx = np.clip(idx, 0, 1999)
    preview = rgb[idx][:, idx]
    fig = plt.figure(figsize=(6, 6), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(preview, interpolation="nearest", origin="upper")
    ax.axis("off")
    fig.savefig("preview.png", dpi=100)
    plt.close(fig)

if __name__ == "__main__":
    main()
