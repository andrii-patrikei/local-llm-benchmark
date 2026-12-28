import numpy as np, fractal_lab as fl
c = complex(-0.743643887037151, 0.131825904205330)
re_min, re_max = c.real - 0.005, c.real + 0.005
im_min, im_max = c.imag - 0.005, c.imag + 0.005
d64 = fl.mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 500, dtype=np.float64)
d32 = fl.mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 500, dtype=np.float32)
print("equal", np.array_equal(d64, d32), "diff", np.sum(d64!=d32), "frac", np.mean(d64==d32))
print("inside", fl.inside_share(d64,500), fl.inside_share(d32,500))
print("d32 min/max", np.min(d32), np.max(d32))
