import numpy as np, fractal_lab as fl
print("point", fl.mandelbrot(-2,0.5,-1.25,1.25,100,100,100,dtype=np.float64)[5,4], "escape_count", fl.escape_count(-1,0,100))
print("area", fl.area_estimate(1000))
