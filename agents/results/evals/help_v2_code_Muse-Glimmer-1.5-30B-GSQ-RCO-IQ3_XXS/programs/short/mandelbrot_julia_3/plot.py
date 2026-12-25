import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    assert counts.size == 2000 * 2000, counts.size
    grid = counts.reshape((2000, 2000))  # row 0 first, row 0 at top

    # Logarithmic scale: t in [0,1] for counts 1..1000.
    # 3, 10, 30, 100 -> clearly different colours.
    safe = np.where(grid == 0, 1, grid)
    t = np.log(safe.astype(np.float64)) / np.log(1000.0)
    t = np.clip(t, 0.0, 1.0)
    # turbo colormap, convert to RGB uint8
    rgba = plt.cm.turbo(t)  # float RGBA in [0,1]
    rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    rgb[grid == 0] = (0, 0, 0)  # set points are black

    # Exact 2000x2000 pixels, no axes/title/border.
    Image.fromarray(rgb).save("mandelbrot.png")

    # 600x600 preview, same picture downsampled.
    img = Image.fromarray(rgb)
    preview = img.resize((600, 600), Image.NEAREST)
    preview.save("preview.png")

if __name__ == "__main__":
    main()
