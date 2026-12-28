import numpy as np, fractal_lab as fl
c = complex(-0.743643887037151, 0.131825904205330)
re_min, re_max = c.real - 0.005, c.real + 0.005
im_min, im_max = c.imag - 0.005, c.imag + 0.005
d64_m = fl.mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 500, dtype=np.float64)
d64_eg = fl.escape_grid(np.zeros((200,200)), np.zeros((200,200)), re_min, re_max, 500, dtype=np.float64)
print("mandelbrot[0,:5]", d64_m[0,:5])
print("escape[0,:5]", d64_eg[0,:5])
print("mandelbrot[199,:5]", d64_m[199,:5], "escape[199,:5]", d64_eg[199,:5])
print("mandelbrot inside", fl.inside_share(d64_m,500), "escape inside", fl.inside_share(d64_eg,500))
