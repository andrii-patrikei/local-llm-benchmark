import fractal_lab as fl
print(dir(fl))
print(type(fl.grid))
print(fl.grid.__doc__)
import inspect; print(inspect.getsourcefile(fl))
print(inspect.getsource(fl.mandelbrot)[:2000])
