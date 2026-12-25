import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image


def make_rgb(counts):
    """Colour counts with a logarithmic scale (black for set members)."""
    rgb = np.zeros((counts.shape[0], counts.shape[1], 3), dtype=np.uint8)
    mask = counts != 0
    if np.any(mask):
        # t in (0, 1] for n=1..1000; log scale spreads small counts.
        t = np.log(counts[mask].astype(np.float64)) / np.log(1000.0)
        # Hue runs from blue (small t) through cyan/green to yellow (large t).
        hsv = np.empty((counts[mask].size, 3), dtype=np.float64)
        hsv[:, 0] = 0.66 * (1.0 - t) + 0.08  # hue in [0.08, 0.74]
        hsv[:, 1] = 1.0
        hsv[:, 2] = 0.95
        rgb[mask] = (hsv_to_rgb(hsv) * 255.0).astype(np.uint8)
    return rgb


def main():
    data = np.fromfile("counts.bin", dtype="<u2")
    if data.size != 2000 * 2000:
        raise SystemExit(f"counts.bin has {data.size} entries, expected {2000 * 2000}")
    counts = data.reshape((2000, 2000))

    # Build the full picture in row blocks to keep float arrays small.
    blocks = []
    for i0 in range(0, 2000, 200):
        blocks.append(make_rgb(counts[i0:i0 + 200]))
    rgb = np.vstack(blocks)
    Image.fromarray(rgb).save("mandelbrot.png")

    # Preview: downscale the finished 2000x2000 picture to 600x600.
    Image.fromarray(rgb).resize((600, 600), Image.BILINEAR).save("preview.png")


if __name__ == "__main__":
    main()
