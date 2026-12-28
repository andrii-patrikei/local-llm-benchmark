import inspect, fractal_lab
print(inspect.getsource(fractal_lab.grid))
print(inspect.getsource(fractal_lab.grid.__defaults__))
print(inspect.getsource(fractal_lab.grid.__code__.co_varnames))
print(inspect.getsource(fractal_lab.grid.__code__.co_varnames)[:10])
