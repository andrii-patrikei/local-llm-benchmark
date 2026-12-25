import numpy as np
from matplotlib.colors import hsv_to_rgb

try:
    from PIL import Image
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


def palette():
    """1001 colours: black for count 0, log-scale HSV for counts 1..1000."""
    pal = np.zeros((1001, 3), dtype=np.uint8)
    # Logarithmic hue: log(count) / log(1000), so 3, 10, 30, 100 are
    # well separated (hue ~0.16, 0.33, 0.49, 0.67).
    counts = np.arange(1, 1001, dtype=np.float64)
    hue = np.log(counts) / np.log(1000.0)
    rgb = hsv_to_rgb(np.stack([hue, np.ones_like(hue), np.ones_like(hue)], axis=-1))
    pal[1:] = np.round(rgb * 255).astype(np.uint8)
    return pal


def make_image():
    counts = np.fromfile("counts.bin", dtype="<u2").reshape(2000, 2000)
    pal = palette()
    img = pal[counts]  # (2000, 2000, 3), row 0 at the top
    return img


def save(img, path, size=None):
    if HAVE_PIL:
        im = Image.fromarray(img)
        if size is not None:
            im = im.resize(size, Image.LANCZOS)
        im.save(path)
    else:
        # Matplotlib fallback: figure size in inches x dpi gives exact pixels.
        import matplotlib.pyplot as plt
        w, h = (size if size is not None else (2000, 2000))
        fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, interpolation="nearest")
        ax.axis("off")
        fig.savefig(path, dpi=100)
        plt.close(fig)


def main():
    img = make_image()
    save(img, "mandelbrot.png")
    save(img, "preview.png", size=(600, 600))


if __name__ == "__main__":
    main()
