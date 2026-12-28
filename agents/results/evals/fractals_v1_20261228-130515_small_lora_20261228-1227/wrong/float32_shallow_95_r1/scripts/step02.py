import numpy as np, fractal_lab as fl
c = complex(-0.743643887037151, 0.131825904205330)
width = 0.01
re_min, re_max = c.real - width/2, c.real + width/2
im_min, im_max = c.imag - width/2, c.imag + width/2
print("bounds", re_min, re_max, im_min, im_max)
h=w=200; mi=500
d64 = fl.mandelbrot(re_min, re_max, im_min, im_max, w, h, mi, dtype=np.float64)
d32 = fl.mandelbrot(re_min, re_max, im_min, im_max, w, h, mi, dtype=np.float32)
print("shapes", d64.shape, d32.shape)
print("equal", np.array_equal(d64, d32))
print("diff count", np.sum(d64 != d32), "of", w*h)
print("frac equal", np.mean(d64 == d32), "frac diff", np.mean(d64 != d32))
print("d32 min/max unique", np.min(d32), np.max(d32), np.unique(d32)[:10], np.unique(d32)[-10:])
print("d64 min/max unique", np.min(d64), np.max(d64), np.unique(d64)[:10], np.unique(d64)[-10:])
print("d64 inside share", fl.inside_share(d64, mi), "d32 inside share", fl.inside_share(d32, mi))
print("first 100 diff indices", np.where(d64!=d32)[:10])
print("d64[0,0] d32[0,0]", d64[0,0], d32[0,0])
print("d64[199,199] d32[199,199]", d64[199,199], d32[199,199])
