import numpy as np, fractal_lab as fl
re_min, re_max = -0.748643887037151, -0.738643887037151
im_min, im_max = -0.13682590420533, -0.12682590420533
print("grid float64", fl.grid(re_min,re_max,im_min,im_max,200,200,dtype=np.float64)[:5,:5])
print("grid float32", fl.grid(re_min,re_max,im_min,im_max,200,200,dtype=np.float32)[:5,:5])
