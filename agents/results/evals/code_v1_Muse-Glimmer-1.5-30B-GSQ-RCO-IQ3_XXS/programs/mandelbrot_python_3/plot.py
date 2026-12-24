import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

ROWS, COLS = 2000, 2000

def make_rgb(counts):
    # counts: uint16 array, row 0 at top.
    rgb = np.zeros(counts.shape + (3,), dtype=np.float64)
    mask = counts > 0
    # Logarithmic scale: t in [0,1] for count 1..1000
    t = np.log(counts[mask].astype(np.float64)) / np.log(1000.0)
    hue = 0.70 * (1.0 - t)          # count 1 -> blue, large -> red
    hsv = np.empty((counts[mask].size, 3), dtype=np.float64)
    hsv[:, 0] = hue
    hsv[:, 1] = 1.0
    hsv[:, 2] = 1.0
    rgb[mask] = hsv_to_rgb(hsv)
    # count 0 stays black (0,0,0)
    return rgb

def save_image(rgb, filename, width_px, height_px):
    fig = plt.figure(figsize=(width_px / 100.0, height_px / 100.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb, interpolation="nearest", origin="upper")
    ax.axis("off")
    fig.savefig(filename, dpi=100)
    plt.close(fig)

def main():
    counts = np.fromfile("counts.bin", dtype='<u2')
    if counts.size != ROWS * COLS:
        raise SystemExit(f"counts.bin has {counts.size} entries, expected {ROWS*COLS}")
    counts = counts.reshape((ROWS, COLS))
    rgb = make_rgb(counts)
    save_image(rgb, "mandelbrot.png", 2000, 2000)

    # Preview: sample 600x600 positions (nearest-neighbour sampling).
    r_idx = np.linspace(0, ROWS - 1, 600).astype(int)
    c_idx = np.linspace(0, COLS - 1, 600).astype(int)
    preview = rgb[r_idx][:, c_idx]
    save_image(preview, "preview.png", 600, 600)

if __name__ == "__main__":
    main()
