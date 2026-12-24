import numpy as np
from PIL import Image


def make_rgb(counts):
    """Map counts to RGB (uint8, H x W x 3).

    Black for count 0 (in the set). Others use a logarithmic scale:
    hue cycles with log10(count), so counts 3, 10, 30 and 100 are
    clearly different colours.
    """
    h, w = counts.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    outside = counts > 0
    # Logarithmic scale: hue (degrees) = 120 * log10(count).
    # 3 -> ~57 deg, 10 -> 120, 30 -> ~177, 100 -> 240.
    safe = np.where(outside, counts, 1)
    hue = 120.0 * np.log10(safe.astype(np.float64))  # only valid outside
    # HSV with S=1, V=0.9, converted to RGB by the standard sector formula.
    h6 = (hue % 360.0) / 60.0
    sector = np.floor(h6).astype(np.int64) % 6
    frac = h6 - np.floor(h6)
    v = 0.9
    # Build RGB in float, then round to uint8.
    r = np.zeros(counts.shape, dtype=np.float64)
    g = np.zeros(counts.shape, dtype=np.float64)
    b = np.zeros(counts.shape, dtype=np.float64)
    # sector 0: (v, v*frac, 0)
    m = sector == 0
    r[m] = v; g[m] = v * frac[m]; b[m] = 0.0
    m = sector == 1
    r[m] = v * (1.0 - frac[m]); g[m] = v; b[m] = 0.0
    m = sector == 2
    r[m] = 0.0; g[m] = v; b[m] = v * frac[m]
    m = sector == 3
    r[m] = 0.0; g[m] = v * (1.0 - frac[m]); b[m] = v
    m = sector == 4
    r[m] = v * frac[m]; g[m] = 0.0; b[m] = v
    m = sector == 5
    r[m] = v; g[m] = 0.0; b[m] = v * (1.0 - frac[m])

    rgb[..., 0] = np.where(outside, np.round(r * 255).astype(np.uint8), 0)
    rgb[..., 1] = np.where(outside, np.round(g * 255).astype(np.uint8), 0)
    rgb[..., 2] = np.where(outside, np.round(b * 255).astype(np.uint8), 0)
    return rgb


def main():
    counts = np.fromfile("counts.bin", dtype=np.uint16)
    if counts.size != 2000 * 2000:
        raise RuntimeError(f"counts.bin has {counts.size} entries, expected 4000000")
    counts = counts.reshape((2000, 2000))

    rgb = make_rgb(counts)
    Image.fromarray(rgb).save("mandelbrot.png")

    # Preview: 600x600, sampled by taking every ~3.33rd row/col via
    # nearest-neighbour block reduction (deterministic, no axes).
    # Use indices round(i * 2000 / 600) for i in 0..599.
    rows = np.linspace(0, 1999, 600).round().astype(np.int64)
    cols = np.linspace(0, 1999, 600).round().astype(np.int64)
    preview = rgb[np.ix_(rows, cols)]
    Image.fromarray(preview).save("preview.png")
    print("wrote mandelbrot.png and preview.png")


if __name__ == "__main__":
    main()
