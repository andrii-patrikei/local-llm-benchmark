import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def main():
    counts = np.fromfile("counts.bin", dtype="<u2").reshape(2000, 2000)
    assert counts.shape == (2000, 2000), counts.shape
    # Logarithmic scale: t = log(count) / log(1000), count >= 1 -> t in (0, 1]
    # Counts 3, 10, 30, 100 map to clearly separated positions on the cmap.
    t = np.zeros(counts.shape, dtype=np.float64)
    mask = counts > 0
    t[mask] = np.log(counts[mask].astype(np.float64)) / np.log(1000.0)
    cmap = plt.get_cmap("turbo")
    rgb = (cmap(t)[:, :, :3] * 255).astype(np.uint8)
    # Set members (count 0) are black.
    rgb[~mask] = 0
    # Save as plain RGB (row 0 at top) via Pillow.
    img = Image.fromarray(rgb)
    img.save("mandelbrot.png")
    # Preview: 600 x 600 from the same RGB image (row 0 at top).
    img.resize((600, 600), Image.NEAREST).save("preview.png")
    print("wrote mandelbrot.png and preview.png", img.size)

main()
