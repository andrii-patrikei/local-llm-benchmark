import fractal_lab as fl
print(fl.grid.__code__.co_filename)
print(fl.mandelbrot.__code__.co_filename)
print(fl.grid.__doc__)
import inspect
print(inspect.getsource(fl.grid))
