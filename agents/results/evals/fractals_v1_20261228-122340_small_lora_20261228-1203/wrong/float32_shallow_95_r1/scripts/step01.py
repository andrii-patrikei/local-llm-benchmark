import fractal_lab, inspect
print([x for x in dir(fractal_lab) if not x.startswith('_')])
print(inspect.getsource(fractal_lab.escape_count))
print(inspect.getsource(fractal_lab.escape_count_decimal))
print(inspect.getsource(fractal_lab.grid))
print(inspect.getsource(fractal_lab.mandelbrot))
print(inspect.getsource(fractal_lab.julia))
