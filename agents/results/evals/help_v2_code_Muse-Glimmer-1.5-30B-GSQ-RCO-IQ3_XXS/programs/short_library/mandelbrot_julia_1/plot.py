import numpy as np
from PIL import Image
from matplotlib.colors import hsv_to_rgb

def main():
    counts = np.fromfile("counts.bin", dtype="<u2").reshape((2000, 2000))
    assert counts.size == 2000 * 2000

    # Logarithmic colour scale: t = log(count) / log(1000), count >= 1.
    # Hue goes from 240 (blue) for count 1 to 0 (red) for count 1000,
    # so counts 3, 10, 30 and 100 get clearly different colours.
    rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
    outside = counts > 0
    t = np.zeros(counts.shape, dtype=np.float64)
    t[outside] = np.log(counts[outside].astype(np.float64)) / np.log(1000.0)
    hsv = np.empty((2000, 2000, 3), dtype=np.float64)
    hsv[..., 0] = 240.0 * (1.0 - t) / 360.0   # hue in [0, 1]
    hsv[..., 1] = 1.0
    hsv[..., 2] = 1.0
    coloured = hsv_to_rgb(hsv) * 255.0
    rgb[outside] = coloured[outside].astype(np.uint8)
    # Points of the set (count == 0) stay black (already 0).

    Image.fromarray(rgb).save("mandelbrot.png")

    # Preview: 600 x 600, sampled uniformly from the 2000 x 2000 grid.
    idx = (np.arange(600) * 2000 // 600).astype(np.int64)
    preview_counts = counts[idx][:, idx]
    preview_rgb = np.zeros((600, 600, 3), dtype=np.uint8)
    out = preview_counts > 0
    tt = np.zeros((600, 600), dtype=np.float64)
    tt[out] = np.log(preview_counts[out].astype(np.float64)) / np.log(1000.0)
    hsv600 = np.empty((600, 600, 3), dtype=np.float64)
    hsv600[..., 0] = 240.0 * (1.0 - tt) / 360.0
    hsv600[..., 1] = 1.0
    hsv600[..., 2] = 1.0
    preview_rgb[out] = (hsv_to_rgb(hsv600) * 255.0)[out].astype(np.uint8)
    Image.fromarray(preview_rgb).save("preview.png")

if __name__ == "__main__":
    main()
