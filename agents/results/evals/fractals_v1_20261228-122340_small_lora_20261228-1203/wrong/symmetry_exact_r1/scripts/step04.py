import inspect, fractal_lab as fl
print(inspect.signature(fl.grid))
print(inspect.signature(fl.mandelbrot))
print(inspect.signature(fl.escape_count))
print(inspect.signature(fl.escape_count_decimal))
# read grid source
print(inspect.getsource(fl.grid)[:2000])
