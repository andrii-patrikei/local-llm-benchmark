"""Turn counts.bin into mandelbrot.png (2000 x 2000) and preview.png (600 x 600)."""
import numpy as np
from PIL import Image

N = 2000
MAXIT = 1000


def make_colormap():
    """Log-scale colour map: 'turbo' if available, otherwise a hand-built rainbow."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import colormaps
        return np.asarray(colormaps["turbo"](np.linspace(0.0, 1.0, 256)))[:, :3]
    except Exception:
        # hue cycles over the count decades, lightness rises slowly
        h = np.linspace(0.0, 3.0, 256)
        r = np.abs(((h[:, None] + np.array([0.0, 0.6667, 0.3333])) % 1.0) - 0.5) * 2.0
        g = np.abs(((h[:, None] + np.array([0.3333, 0.0, 0.6667])) % 1.0) - 0.5) * 2.0
        b = np.abs(((h[:, None] + np.array([0.6667, 0.3333, 0.0])) % 1.0) - 0.5) * 2.0
        rgb = np.stack([r, g, b], axis=1)
        rgb = 0.15 + 0.85 * rgb
        return rgb


def main():
    raw = np.fromfile("counts.bin", dtype="<u2")
    if raw.size != N * N:
        raise SystemExit("counts.bin has %d values, expected %d" % (raw.size, N * N))
    grid = raw.reshape(N, N)  # row 0 = top of the picture

    inside = grid == 0
    c = grid.astype(np.float32)
    np.maximum(c, 1.0, out=c)          # colour of the set points is irrelevant (black)
    t = np.log(c, dtype=np.float32) / np.log(float(MAXIT))   # logarithmic scale
    np.clip(t, 0.0, 1.0, out=t)

    cmap = make_colormap()[:, :3]
    idx = np.rint(t * 255.0).astype(np.uint8)
    np.clip(idx, 0, 255, out=idx)
    rgb = (cmap[idx] * 255.0).astype(np.uint8)
    rgb[inside] = 0                    # the points of the set are black

    img = Image.fromarray(rgb, "RGB")
    img.save("mandelbrot.png")
    prev = img.resize((600, 600), Image.LANCZOS)
    prev.save("preview.png")

    a = np.asarray(Image.open("mandelbrot.png"))
    b = np.asarray(Image.open("preview.png"))
    print("mandelbrot.png", a.shape, "preview.png", b.shape)
    print("black share = %.4f" % float((rgb[inside].sum(axis=1) == 0).mean()))
    for k in (3, 10, 30, 100):
        col = cmap[int(np.rint(np.log(k) / np.log(MAXIT) * 255.0))]
        print("count %3d -> rgb %s" % (k, np.round(col * 255).astype(int)))
    keys = [3, 10, 30, 100]
    cols = [cmap[int(np.rint(np.log(k) / np.log(MAXIT) * 255.0))] * 255 for k in keys]
    dmin = min(np.linalg.norm(cols[i] - cols[j])
               for i in range(4) for j in range(i + 1, 4))
    print("smallest colour distance among 3/10/30/100 = %.1f" % dmin)


if __name__ == "__main__":
    main()
