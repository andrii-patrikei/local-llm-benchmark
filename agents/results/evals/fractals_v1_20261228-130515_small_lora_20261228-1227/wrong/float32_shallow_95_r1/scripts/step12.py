import numpy as np, fractal_lab as fl
c = complex(-0.743643887037151, 0.131825904205330)
re_min, re_max = c.real - 0.005, c.real + 0.005
im_min, im_max = c.imag - 0.005, c.imag + 0.005
re, im = fl.grid(re_min, re_max, im_min, im_max, 200, 200, dtype=np.float64)
d64_m = fl.mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 500, dtype=np.float64)
d64_eg = fl.escape_grid(re, im, re_min, re_max, 500, dtype=np.float64)
print("mandelbrot inside", fl.inside_share(d64_m,500), "escape_grid_inside", fl.inside_share(d64_eg,500))
print("mandelbrot unique", np.min(d64_m), np.max(d64_m), np.unique(d64_m)[:5], np.unique(d64_m)[-5:])
print("escape_grid unique", np.min(d64_eg), np.max(d64_eg), np.unique(d64_eg)[:5], np.unique(d64_eg)[-5:])
print("mandelbrot[0,0]", d64_m[0,0], "escape_grid[0,0]", d64_eg[0,0])
print("equal", np.array_equal(d64_m, d64_eg), "diff", np.sum(d64_m!=d64_eg))
# Also escape_grid with zeros as before
d64_eg0 = fl.escape_grid(np.zeros((200,200)), np.zeros((200,200)), re_min, re_max, 500, dtype=np.float64)
print("zeros escape_grid equal to mandelbrot", np.array_equal(d64_eg, d64_eg0), "diff", np.sum(d64_eg!=d64_eg0))
# float32 versions with grid coords
d32_m = fl.mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 500, dtype=np.float32)
d32_eg = fl.escape_grid(re, im, re_min, re_max, 500, dtype=np.float32)
print("float32 mandelbrot inside", fl.inside_share(d32_m,500), "float32 escape_grid inside", fl.inside_share(d32_eg,500))
print("float32 mandelbrot unique", np.min(d32_m), np.max(d32_m), np.unique(d32_m)[:5], np.unique(d32_m)[-5:])
print("float32 escape_grid unique", np.min(d32_eg), np.max(d32_eg), np.unique(d32_eg)[:5], np.unique(d32_eg)[-5:])
print("float32 mandelbrot vs escape_grid equal", np.array_equal(d32_m, d32_eg), "diff", np.sum(d32_m!=d32_eg))
print("float32 mandelbrot vs zeros escape_grid equal", np.array_equal(d32_m, d64_eg0), "diff", np.sum(d32_m!=d64_eg0))
print("float32 mandelbrot vs float64 zeros escape_grid equal", np.array_equal(d32_m, d64_eg0), "diff", np.sum(d32_m!=d64_eg0))
print("float32 mandelbrot vs float64 mandelbrot equal", np.array_equal(d32_m, d64_m), "diff", np.sum(d32_m!=d64_m))
