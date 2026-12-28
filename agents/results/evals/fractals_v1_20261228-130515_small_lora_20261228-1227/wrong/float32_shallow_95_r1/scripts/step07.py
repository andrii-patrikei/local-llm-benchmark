import numpy as np, fractal_lab as fl
print("point (5,4) mandelbrot", fl.mandelbrot(-2,0.5,-1.25,1.25,100,100,dtype=np.float64)[5,4], "escape_count", fl.escape_count(-1,0,100))
print("point mandelbrot float32", fl.mandelbrot(-2,0.5,-1.25,1.25,100,100,dtype=np.float32)[5,4])
print("area estimate", fl.area_estimate(1000))
