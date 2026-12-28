import os, inspect; print(os.listdir('.')); print(inspect.getfile(inspect.currentmodule))
import fractal_lab, numpy as np
print("baselines")
print(escape_count(1,0,500), escape_count(-1,0,500))
print("area_estimate", fractal_lab.area_estimate(1000, n=600, view=fractal_lab.FULL_VIEW))
print("inside_share", fractal_lab.inside_share(fractal_lab.mandelbrot(-2,0.5,-1.25,1.25,600,600,1000)))
print("grid points", fractal_lab.grid(-2,0.5,-1.25,1.25,600,600))
