import numpy as np, fractal_lab as fl
re_min, re_max = -0.748643887037151, -0.738643887037151
im_min, im_max = -0.13682590420533, -0.12682590420533
re, im = fl.grid(re_min,re_max,im_min,im_max,200,200,dtype=np.float64)
print("shape", re.shape, "first", re[0,:5], "last", re[-5,:5])
print("im first", im[0,:5], "last", im[-5,:5])
re3, im3 = fl.grid(re_min,re_max,im_min,im_max,200,200,dtype=np.float32)
print("float32 first", re3[0,:5])
