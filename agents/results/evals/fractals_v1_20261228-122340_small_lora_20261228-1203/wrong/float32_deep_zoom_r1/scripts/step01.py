import fractal_lab as fl, numpy as np
print([x for x in dir(fl) if not x.startswith('_')])
print(fl.grid(-2.0, 0.5, -1.25, 1.25, 100, 100, np.float64))
print(fl.grid(-2.0, 0.5, -1.25, 1.25, 100, 100, np.float32))
print("view:", fl.zoom_view(-0.743643887037151, 0.131825904205330, 1e-5))
c = np.array(-0.743643887037151+0.131825904205330j)
print("c:", c)
print("c repr:", repr(c))
