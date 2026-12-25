import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    assert counts.size == 2000 * 2000, counts.size
    grid = counts.reshape((2000, 2000))  # row 0 first, row 0 at top

    # Logarithmic scale: t = log(count) / log(1000), so 3, 10, 30, 100
    # are clearly separated. Use a rainbow (turbo) colour map.
    cmap = plt.get_cmap("turbo")
    # Build RGB array directly.
    rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
    # Non-set points: colour by log scale.
    mask = grid > 0
    # t in (0, 1]; avoid log(0) for set points.
    t = np.log(grid[mask].astype(np.float64)) / np.log(1000.0)
    rgba = cmap(t)  # (N, 4) floats in [0,1]
    rgb[mask] = (rgba[:, :3] * 255).astype(np.uint8)
    # Set points (count 0) stay black (already 0).

    # Full picture, exactly 2000x2000, no axes/title/border.
    # Save directly from the RGB array via Pillow for exact size.
    Image.fromarray(rgb, mode="RGB").save("mandelbrot.png")

    # Preview 600x600, same picture downsampled.
    # Use area averaging via PIL (LANCZOS is fine for preview).
    preview = Image.fromarray(rgb, mode="RGB").resize((600, 600), Image.LANCZOS)
    preview.save("preview.png")

if __name__ == "__main__":
    main()
