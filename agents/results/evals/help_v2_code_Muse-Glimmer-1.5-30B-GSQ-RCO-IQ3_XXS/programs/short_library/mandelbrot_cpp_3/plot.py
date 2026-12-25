import numpy as np
from PIL import Image
import matplotlib.colors

def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    if counts.size != 2000 * 2000:
        raise SystemExit(f"counts.bin has {counts.size} values, expected 4000000")
    grid = counts.reshape((2000, 2000))

    # Logarithmic colour scale: t = log(n) / log(1000), in [0,1]
    # for n >= 1. Map t to HSV hue spanning red -> violet/blue,
    # with full saturation and value, so 3, 10, 30, 100 are distinct.
    t = np.zeros(grid.shape, dtype=np.float64)
    mask = grid > 0
    t[mask] = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
    # Hue: 0.0 (red) to 0.75 (violet-blue); avoid pure black/blue overlap
    hue = t * 0.75
    hsv = np.stack([hue, np.ones_like(hue), np.ones_like(hue)], axis=-1)
    rgb = matplotlib.colors.hsv_to_rgb(hsv)
    rgb[~mask] = 0.0  # set members black
    img = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")
    img.save("mandelbrot.png")

    preview = img.resize((600, 600), Image.NEAREST)
    preview.save("preview.png")

if __name__ == "__main__":
    main()
