import numpy as np
from PIL import Image


def hsv_to_rgb(h, s, v):
    """Vectorised HSV -> RGB, h,s,v arrays in [0,1]. Returns float array."""
    h = np.mod(h, 1.0)
    i = np.floor(h * 6.0).astype(np.int64)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    # Stack by sector i % 6
    r = np.empty_like(v)
    g = np.empty_like(v)
    b = np.empty_like(v)
    # sector 0: (v, t, p); 1: (q, v, p); 2: (p, v, t)
    # 3: (p, q, v); 4: (t, p, v); 5: (v, p, q)
    mask = i % 6 == 0
    r[mask], g[mask], b[mask] = v[mask], t[mask], p[mask]
    mask = i % 6 == 1
    r[mask], g[mask], b[mask] = q[mask], v[mask], p[mask]
    mask = i % 6 == 2
    r[mask], g[mask], b[mask] = p[mask], v[mask], t[mask]
    mask = i % 6 == 3
    r[mask], g[mask], b[mask] = p[mask], q[mask], v[mask]
    mask = i % 6 == 4
    r[mask], g[mask], b[mask] = t[mask], p[mask], v[mask]
    mask = i % 6 == 5
    r[mask], g[mask], b[mask] = v[mask], p[mask], q[mask]
    return np.stack([r, g, b], axis=-1)


def make_rgb(counts):
    # counts: uint16 array (2000, 2000), row 0 = top.
    # Black for the set (count 0); logarithmic colour for the rest.
    n = counts.astype(np.float32)
    # v = log(n) / log(1000); n=1 -> 0, n=1000 -> 1.
    # Hue goes from purple/blue (low) through green/yellow/orange (high).
    with np.errstate(divide='ignore', invalid='ignore'):
        v = np.log(np.maximum(n, 1.0)) / np.log(1000.0)
    v = np.clip(v, 0.0, 1.0)
    hue = np.float32(0.66) * (1.0 - v)  # 0.66 (purple-blue) down to 0 (red)
    rgb = hsv_to_rgb(hue, np.ones_like(v), np.full_like(v, np.float32(0.95)))
    rgb[counts == 0] = 0.0
    return (np.clip(rgb * 255.0, 0, 255)).astype(np.uint8)


def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    if counts.size != 2000 * 2000:
        raise SystemExit(f"counts.bin has {counts.size} entries, expected 4000000")
    counts = counts.reshape(2000, 2000)
    rgb = make_rgb(counts)

    # Full picture: one pixel per point, row 0 at top (PIL keeps row order).
    Image.fromarray(rgb, mode="RGB").save("mandelbrot.png")

    # Preview: 600x600 nearest-sampled from the same picture.
    idx = np.linspace(0, 1999, 600).astype(np.int64)
    preview = rgb[np.ix_(idx, idx)]
    Image.fromarray(preview, mode="RGB").save("preview.png")


if __name__ == "__main__":
    main()
