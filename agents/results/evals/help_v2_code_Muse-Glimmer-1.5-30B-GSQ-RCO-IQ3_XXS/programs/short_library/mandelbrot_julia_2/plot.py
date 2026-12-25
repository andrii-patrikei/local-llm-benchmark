import numpy as np
from matplotlib import colors
from matplotlib import image

def main():
    counts = np.fromfile("counts.bin", dtype=np.uint16)
    assert counts.size == 2000 * 2000, f"expected 4000000 counts, got {counts.size}"
    grid = counts.reshape((2000, 2000))  # row 0 first, row 0 at top

    # Logarithmic colour scale for counts >= 1.
    # t = log(n)/log(1000) in (0,1]; hue goes from purple/blue (small n)
    # through cyan/green to red (large n), so 3, 10, 30, 100 differ clearly.
    t = np.log(np.maximum(grid, 1).astype(np.float64)) / np.log(1000.0)
    # hue in [0,1]: 0.85 (purple) down to 0 (red)
    hsv = np.empty((2000, 2000, 3), dtype=np.float64)
    hsv[..., 0] = 0.85 * (1.0 - t)
    hsv[..., 1] = 0.85
    hsv[..., 2] = 0.95
    rgb = colors.hsv_to_rgb(hsv)
    rgb[grid == 0] = (0.0, 0.0, 0.0)  # set points are black
    img = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Full picture, exactly 2000x2000, row 0 at top.
    image.imsave("mandelbrot.png", img, origin="upper")

    # Preview: 600x600 by nearest-neighbour downsampling.
    idx = (np.arange(600) * 2000 // 600)
    preview = img[idx][:, idx]
    assert preview.shape == (600, 600, 3)
    image.imsave("preview.png", preview, origin="upper")

if __name__ == "__main__":
    main()
