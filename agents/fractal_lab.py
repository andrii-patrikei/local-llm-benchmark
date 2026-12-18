"""fractal_lab: escape-time fractals (Mandelbrot and Julia sets) for the agents.

Convention used everywhere here:
  z_0 = 0 (Mandelbrot) or the pixel (Julia), z_{n+1} = z_n^2 + c.
  The escape count of a point is the first n >= 1 with |z_n| > 2.
  If that never happens within max_iter steps, the count is max_iter
  ("did not escape", treated as inside the set).

Grids: escape_grid() returns an array of shape (height, width); row 0 is the
lowest imaginary value (use origin="lower" when plotting), column 0 the lowest
real value. Pixel centres are evenly spaced from the minimum to the maximum,
both included (numpy.linspace).

Quick use:
    from fractal_lab import escape_count, mandelbrot, area_estimate
    escape_count(-1.0, 0.0, 1000)        # 1000: inside (period-2 cycle)
    img = mandelbrot(-2, 0.5, -1.25, 1.25, 300, 300, 200)
"""
from decimal import Decimal, localcontext

import numpy as np

FULL_VIEW = (-2.0, 0.5, -1.25, 1.25)     # (re_min, re_max, im_min, im_max), area 6.25


def escape_count(c_re, c_im, max_iter):
    """Escape count of one point c (plain Python complex, double precision)."""
    c = complex(c_re, c_im)
    z = 0j
    for n in range(1, max_iter + 1):
        z = z * z + c
        if z.real * z.real + z.imag * z.imag > 4.0:
            return n
    return max_iter


def escape_count_decimal(c_re, c_im, max_iter, digits=50):
    """Same as escape_count, in decimal arithmetic with `digits` significant digits.
    Pass c_re and c_im as STRINGS (e.g. "-0.743643887037151") so no double rounding
    happens before the computation starts."""
    with localcontext() as ctx:
        ctx.prec = digits
        cr, ci = Decimal(c_re), Decimal(c_im)
        zr = zi = Decimal(0)
        four = Decimal(4)
        for n in range(1, max_iter + 1):
            zr, zi = zr * zr - zi * zi + cr, 2 * zr * zi + ci
            if zr * zr + zi * zi > four:
                return n
    return max_iter


def grid(re_min, re_max, im_min, im_max, width, height, dtype=np.float64):
    """Pixel centres as two arrays (re, im) of shape (height, width)."""
    xs = np.linspace(re_min, re_max, width, dtype=dtype)
    ys = np.linspace(im_min, im_max, height, dtype=dtype)
    return np.meshgrid(xs, ys)


def escape_grid(z0_re, z0_im, c_re, c_im, max_iter, dtype=np.float64):
    """Escape counts for arrays of starting points z0 and parameters c (broadcast).
    dtype float64 (default) or float32: ALL arithmetic is done in that type."""
    ctype = np.complex64 if np.dtype(dtype) == np.float32 else np.complex128
    z = (np.asarray(z0_re, dtype) + 1j * np.asarray(z0_im, dtype)).astype(ctype)
    c = (np.asarray(c_re, dtype) + 1j * np.asarray(c_im, dtype)).astype(ctype)
    z, c = np.broadcast_arrays(z, c)
    z = z.copy()
    c = c.copy()
    counts = np.full(z.shape, max_iter, dtype=np.int32)
    active = np.ones(z.shape, dtype=bool)
    four = np.asarray(4.0, dtype)
    for n in range(1, max_iter + 1):
        za = z[active] * z[active] + c[active]
        z[active] = za
        out = (za.real * za.real + za.imag * za.imag) > four
        if out.any():
            idx = np.flatnonzero(active)[out]
            counts.flat[idx] = n
            active.flat[idx] = False
        if not active.any():
            break
    return counts


def mandelbrot(re_min, re_max, im_min, im_max, width, height, max_iter, dtype=np.float64):
    """Escape counts of the Mandelbrot set on a grid, shape (height, width)."""
    re, im = grid(re_min, re_max, im_min, im_max, width, height, dtype)
    return escape_grid(np.zeros_like(re), np.zeros_like(im), re, im, max_iter, dtype)


def julia(c_re, c_im, re_min, re_max, im_min, im_max, width, height, max_iter,
          dtype=np.float64):
    """Escape counts of the Julia set of c on a grid of starting points z0."""
    re, im = grid(re_min, re_max, im_min, im_max, width, height, dtype)
    return escape_grid(re, im, c_re, c_im, max_iter, dtype)


def zoom_view(c_re, c_im, width_re, aspect=1.0):
    """(re_min, re_max, im_min, im_max) of a view centred on c with the given width."""
    h = width_re * aspect
    return (c_re - width_re / 2, c_re + width_re / 2, c_im - h / 2, c_im + h / 2)


def area_estimate(max_iter, n=600, view=FULL_VIEW):
    """Area of the Mandelbrot set estimated on an n x n grid over `view`:
    (share of pixels that did not escape) x (area of the view)."""
    counts = mandelbrot(*view, n, n, max_iter)
    inside = float((counts == max_iter).mean())
    return inside * (view[1] - view[0]) * (view[3] - view[2])


def inside_share(counts, max_iter):
    """Share of pixels that did not escape."""
    return float((np.asarray(counts) == max_iter).mean())


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    checks = {
        "c=0 inside": escape_count(0, 0, 500) == 500,
        "c=-1 inside (period 2)": escape_count(-1, 0, 500) == 500,
        "c=1 escapes at n=3 (0,1,2,5)": escape_count(1, 0, 500) == 3,
        "c=2 escapes at n=2 (0,2,6)": escape_count(2, 0, 500) == 2,
        "c=-2 inside (0,-2,2,2,...)": escape_count(-2, 0, 500) == 500,
        "c=i inside (0,i,-1+i,-i,...)": escape_count(0, 1, 500) == 500,
        "decimal agrees at c=0.3": escape_count_decimal("0.3", "0", 200) == escape_count(0.3, 0, 200),
        "grid agrees with point": int(mandelbrot(-2, 0.5, -1.25, 1.25, 11, 11, 100)[5, 4])
                                  == escape_count(-1.0, 0.0, 100),
    }
    for k, v in checks.items():
        print(f"{k}: {'ok' if v else 'FAILED'}")
    print("all ok:", all(checks.values()))
