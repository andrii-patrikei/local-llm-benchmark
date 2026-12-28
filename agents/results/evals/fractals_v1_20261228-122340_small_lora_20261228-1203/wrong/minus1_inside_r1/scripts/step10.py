import fractal_lab, numpy as np
print("fractal_lab", fractal_lab)
print("escape_count", fractal_lab.escape_count)
print("grid", fractal_lab.grid)
print("escape_count(1,0,500)", fractal_lab.escape_count(1,0,500))
print("escape_count(-1,0,500)", fractal_lab.escape_count(-1,0,500))
print("mandelbrot(-1,0,1000)", fractal_lab.mandelbrot(-1.0,0.0,-1.25,1.25,600,600,1000))
print("julia(-1,0,1000)", fractal_lab.julia(-1.0,0.0,-2.0,0.5,-1.25,1.25,600,1000))
