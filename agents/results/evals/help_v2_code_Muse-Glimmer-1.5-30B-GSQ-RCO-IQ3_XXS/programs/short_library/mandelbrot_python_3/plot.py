import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image


def main():
    counts = np.fromfile("counts.bin", dtype='<u2')
    if counts.size != 2000 * 2000:
        raise SystemExit(f"counts.bin has {counts.size} values, expected 4000000")
    counts = counts.reshape((2000, 2000))

    # Logarithmic scale: t = log(count) / log(1000), so counts
    # 3, 10, 30 and 100 map to clearly different hues.
    rgb = np.zeros((2000, 2000, 3), dtype=np.uint8)
    escaped = counts > 0
    t = np.log(counts[escaped].astype(np.float64)) / np.log(1000.0)
    # HSV with full saturation/value; hue = t (0..1).
    hsv = np.stack([t * 0.85, np.ones_like(t), np.ones_like(t)], axis=-1)
    rgb[escaped] = np.round(hsv_to_rgb(hsv) * 255).astype(np.uint8)
    # Points of the set (count 0) stay black (already zero).

    Image.fromarray(rgb, mode="RGB").save("mandelbrot.png")
    Image.fromarray(rgb, mode="RGB").resize((600, 600), Image.NEAREST).save("preview.png")


if __name__ == "__main__":
    main()
