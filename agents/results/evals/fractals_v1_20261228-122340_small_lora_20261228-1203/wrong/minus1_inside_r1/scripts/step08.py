import os, fractal_lab
print(os.listdir('.'))
print(os.listdir(os.path.join(os.path.dirname(fractal_lab.__file__), '..')))
print(fractal_lab.__file__)
print(dir(fractal_lab))
