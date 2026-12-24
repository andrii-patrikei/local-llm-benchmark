#!/usr/bin/env python3
"""Pictures from counts.bin.

mandelbrot.png : 2000 x 2000 pixels, one pixel per point, row 0 at the top,
                 points of the set black, the others coloured by their count
                 on a logarithmic scale (so counts 3, 10, 30, 100 differ).
preview.png    : the same picture at 600 x 600 pixels.
No axes, no title, no border.
"""

import numpy as np

ROWS = 2000
COLS = 2000
PREVIEW = 600


def read_counts():
    counts = np.fromfile("counts.bin", dtype="<u2")
    if counts.size != ROWS * COLS:
        raise RuntimeError("counts.bin has %d values, expected %d"
                           % (counts.size, ROWS * COLS))
    return counts.reshape(ROWS, COLS)          # row 0 first -> top of picture


def pick_cmap():
    import matplotlib
    for name in ("turbo", "nipy_spectral", "gist_rainbow", "hsv"):
        if name in matplotlib.colormaps:
            return name
    raise RuntimeError("no suitable colormap")


def colour_image(counts):
    """RGB uint8 array: set -> black, others -> colour by log(count)."""
    import matplotlib
    name = pick_cmap()
    cmap = matplotlib.colormaps[name]
    hi = np.log(1000.0)                        # largest possible count
    flat = counts.ravel()
    vals = np.zeros(flat.size, dtype=np.float64)
    pos = flat > 0
    vals[pos] = np.log(flat[pos].astype(np.float64)) / hi
    rgb = cmap(vals).reshape(counts.shape[0], counts.shape[1], 4)
    out = np.array(rgb[:, :, :3] * 255.0 + 0.5, dtype=np.uint8)
    out[counts == 0] = 0                       # points of the set: black
    for c in (3, 10, 30, 100):
        col = np.array(cmap(float(np.log(c) / hi))[:3]) * 255.0
        print("count %3d -> RGB (%d, %d, %d)" % ((c,) + tuple(np.round(col).astype(int))))
    return out


def save_png(array, path, w, h):
    """Save array (h x w RGB) as a PNG of exactly w x h pixels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(array, interpolation="nearest")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    try:
        from llm_tools import check_figure
        problems = check_figure(fig)
        if problems:
            print("layout problems:", problems)
    except Exception:
        pass
    fig.savefig(path, dpi=dpi, pad_inches=0, facecolor="black")
    plt.close(fig)

    size = png_size(path)
    if size != (w, h):
        # exact fallback: write the pixel array directly
        mpimg.imsave(path, array)
        size = png_size(path)
        print("%s re-written with imsave" % path)
    print("%s: %d x %d" % (path, size[0], size[1]))
    return size


def png_size(path):
    """(width, height) of a PNG, read from its header (no PIL needed)."""
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("%s is not a PNG" % path)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def main():
    counts = read_counts()
    n_set = int(np.count_nonzero(counts == 0))
    print("points of the set: %d of %d (area %.4f)"
          % (n_set, counts.size, n_set * 6.25 / counts.size))
    print("counts present: min %d (excluding 0), max %d"
          % (int(counts[counts > 0].min()), int(counts.max())))

    img = colour_image(counts)
    save_png(img, "mandelbrot.png", ROWS, COLS)

    # preview: same picture, 600 x 600 pixels (even sampling of rows/cols)
    ri = np.linspace(0, ROWS - 1, PREVIEW).round().astype(int)
    ci = np.linspace(0, COLS - 1, PREVIEW).round().astype(int)
    save_png(img[np.ix_(ri, ci)], "preview.png", PREVIEW, PREVIEW)


if __name__ == "__main__":
    main()