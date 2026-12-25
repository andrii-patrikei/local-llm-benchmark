import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    assert counts.size == 2000 * 2000, f"expected 4000000 counts, got {counts.size}"
    grid = counts.reshape((2000, 2000))  # row 0 first (top)

    # Logarithmic scale: t = log(count) / log(1000), so counts 3, 10, 30, 100
    # map to ~0.18, 0.33, 0.49, 0.66 -- clearly different colours.
    cmap = plt.cm.turbo
    # Precompute RGB for every possible count 1..1000.
    lut = np.zeros((1001, 3), dtype=np.uint8)
    for c in range(1, 1001):
        t = np.log(c) / np.log(1000.0)
        lut[c] = (np.array(cmap(t)[:3]) * 255.0).astype(np.uint8)
    lut[0] = (0, 0, 0)  # set members are black

    rgb = lut[grid]  # shape (2000, 2000, 3), row 0 at top
    img = Image.fromarray(rgb)
    img.save("mandelbrot.png")

    preview = img.resize((600, 600), Image.NEAREST)
    preview.save("preview.png")

if __name__ == "__main__":
    main()
