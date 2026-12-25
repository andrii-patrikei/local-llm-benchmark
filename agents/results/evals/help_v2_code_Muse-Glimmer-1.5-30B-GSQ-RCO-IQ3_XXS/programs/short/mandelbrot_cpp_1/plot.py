import numpy as np
from PIL import Image
import matplotlib.cm as cm


def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    if counts.size != 2000 * 2000:
        raise SystemExit(f"unexpected counts size {counts.size}")
    counts = counts.reshape((2000, 2000))

    # Logarithmic colour scale: t = log(count)/log(1000), so
    # counts 3, 10, 30, 100 map to clearly different colours.
    lut = np.zeros((1001, 3), dtype=np.uint8)
    cs = np.arange(1, 1001, dtype=np.float64)
    t = np.log(cs) / np.log(1000.0)
    rgba = cm.turbo(t)  # shape (1000, 4)
    lut[1:] = (rgba[:, :3] * 255).astype(np.uint8)
    # lut[0] stays black (points in the set).

    rgb = lut[counts]  # (2000, 2000, 3), row 0 at the top
    img = Image.fromarray(rgb, mode="RGB")
    img.save("mandelbrot.png")
    preview = img.resize((600, 600), Image.BOX)
    preview.save("preview.png")


if __name__ == "__main__":
    main()
