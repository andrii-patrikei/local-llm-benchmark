import fractal_lab, numpy as np
print("baseline checks:")
print(fractal_lab.escape_count(1, 0, 500), fractal_lab.escape_count(-1, 0, 500))
print("grid check:", fractal_lab.grid(-2.0, 0.5, -1.25, 1.25, 600, 600, 1000)[:3, :3])
print("mandelbrot(-1,0,1000):", fractal_lab.mandelbrot(-1.0, 0.0, -1.25, 1.25, 600, 600, 1000))
print("julia(-1,0,1000):", fractal_lab.julia(-1.0, 0.0, -2.0, 0.5, -1.25, 1.25, 600, 1000))
print("area_estimate:", fractal_lab.area_estimate(1000, n=600, view='FULL_VIEW'))
