import fractal_lab
print(dir(fractal_lab))
print([x for x in dir(fractal_lab) if 'escape' in x.lower()])
import inspect
print(inspect.getsource(fractal_lab.escape_count))
