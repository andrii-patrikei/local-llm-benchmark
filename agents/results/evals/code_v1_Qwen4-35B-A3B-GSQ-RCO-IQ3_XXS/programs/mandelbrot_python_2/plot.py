#!/usr/bin/env python3
"""Pictures of counts.bin: mandelbrot.png (2000 x 2000) and preview.png (600 x 600).

Points of the set (count 0) are black, the others are coloured by count on a
logarithmic scale, so counts 3, 10, 30 and 100 get clearly different colours.
No axes, no title, no border.
"""

import numpy as np
from PIL import Image

N = 2000                 # side of the count grid
PREVIEW = 600            # side of the preview
MAX_COUNT = 1000         # largest possible count -> t = 1
try:
    import matplotlib
    _CMAPS = matplotlib.colormaps
except Exception:                                   # pragma: no cover
    _CMAPS = None


def read_counts(path='counts.bin'):
    """The counts as a (N, N) uint16 array, row 0 first."""
    flat = np.fromfile(path, dtype='<u2')
    if flat.size != N * N:
        raise SystemExit('counts.bin has %d counts, expected %d'
                         % (flat.size, N * N))
    return flat.reshape(N, N)


def colour_table():
    """A colormap that spreads the whole log range over clearly different hues."""
    for name in ('turbo', 'hsv', 'nipy_spectral', 'viridis'):
        if _CMAPS is not None and name in _CMAPS:
            return _CMAPS[name], name
    if _CMAPS is None:                              # pragma: no cover
        raise SystemExit('matplotlib is needed for the colours')
    return _CMAPS['viridis'], 'viridis'


def colourise(counts, levels=1024):
    """(N, N, 3) uint8 image: black inside the set, log(colour) outside.

    The log scale is sampled at `levels` steps of a palette, which keeps the
    memory use small while counts 3, 10, 30 and 100 stay clearly different.
    """
    cmap, name = colour_table()
    lut = np.round(np.asarray(cmap(np.linspace(0.0, 1.0, levels)),
                              dtype=np.float64)[:, :3] * 255.0).astype(np.uint8)
    c = counts.astype(np.float64)
    t = np.log(np.maximum(c, 1.0)) / np.log(MAX_COUNT)   # counts -> [0, 1]
    np.clip(t, 0.0, 1.0, out=t)
    inside = c == 0.0
    del c
    step = np.round(t * (levels - 1)).astype(np.uint32)
    del t
    img = lut[step]                                      # (N, N, 3) uint8
    del step
    img[inside] = 0.0
    return img, name


def write_png(path, rgb, check_figure=None):
    """Write rgb as a PNG of exactly rgb.shape[1] x rgb.shape[0] pixels."""
    height, width = rgb.shape[:2]
    Image.fromarray(rgb, 'RGB').save(path)
    with Image.open(path) as opened:
        if opened.size != (width, height):
            raise SystemExit('%s is %s, expected %s'
                             % (path, opened.size, (width, height)))
    if check_figure is None:                        # optional visual check
        return
    try:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_axis_off()
        ax.imshow(rgb, interpolation='nearest')
        check_figure(fig)
        plt.close(fig)
    except Exception as exc:                        # never block the output
        print('check_figure skipped: %s' % exc)


def main():
    counts = read_counts()
    rgb, name = colourise(counts)
    print('colormap: %s, in-set pixels %d' % (name, int(np.count_nonzero(counts == 0))))
    for k in (3, 10, 30, 100):
        t = np.log(k) / np.log(MAX_COUNT)
        col = np.round(np.asarray(colour_table()[0](t), dtype=float)[:3] * 255).astype(int)
        print('  count %4d -> t=%.3f rgb=%s' % (k, t, tuple(col)))

    try:                                            # only present in the dev folder
        from llm_tools import check_figure
    except Exception:
        check_figure = None

    write_png('mandelbrot.png', rgb, check_figure)
    preview = Image.fromarray(rgb, 'RGB').resize((PREVIEW, PREVIEW), Image.LANCZOS)
    preview.save('preview.png')
    with Image.open('preview.png') as opened:
        print('mandelbrot.png 2000x2000, preview.png %dx%d' % opened.size)


if __name__ == '__main__':
    main()
