import fractal_lab as fl
import numpy as np
print([x for x in dir(fl) if not x.startswith('_')])
print(fl.grid(-2.0,0.5,-1.25,1.25,401,401,300))
print(fl.mandelbrot(-2.0,0.5,-1.25,1.25,401,401,300))
print("first 3:", np.array(fl.mandelbrot(-2.0,0.5,-1.25,1.25,401,401,300))[:3])
print("baseline:", fl.escape_count(0,0,300), fl.escape_count(-1,0,300))
print("first 10 rows:", np.array(fl.mandelbrot(-2.0,0.5,-1.25,1.25,401,401,300))[:10])
