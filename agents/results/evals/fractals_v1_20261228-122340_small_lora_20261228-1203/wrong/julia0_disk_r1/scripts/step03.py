import fractal_lab as fl
import numpy as np
c = 0.0
grid = fl.grid(-2.0, 2.0, -2.0, 2.0, 401, 401)
z0 = np.array([0.0, 0.0])
max_iter = 200
counts = fl.julia(c, 0.0, -2.0, 2.0, -2.0, 2.0, 401, 401, max_iter)
print("counts shape", counts.shape, "min", counts.min(), "max", counts.max())
n = counts.size
non_esc = (counts < max_iter)
share = non_esc.mean()
print("share non-escaping", share, "/", n, "/", max_iter)
print("pi/16", np.pi/16)
print("diff", share - np.pi/16, "abs", np.abs(share - np.pi/16))
print("frac diff <0.01?", (share - np.pi/16) < 0.01)
print("frac diff >0.01?", (share - np.pi/16) > 0.01)
print("counts == max_iter count", np.sum(counts == max_iter))
print("area_estimate", fl.area_estimate(200, n=600, view='FULL_VIEW'))
print("inside_share mandelbrot", fl.inside_share(fl.mandelbrot(-2,2,-2,2,401,401,1000),1000))
# sanity with escape_grid for z0
print("escape_grid z0", fl.escape_grid(z0, c, max_iter, np.float64))
