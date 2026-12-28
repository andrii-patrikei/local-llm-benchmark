import fractal_lab as fl
import numpy as np
z0 = np.array([0.0, 0.0])
counts = fl.escape_grid(z0, 0.0, 200, np.float64)
print("escape_grid counts", counts.shape, "min", counts.min(), "max", counts.max())
print("share non-escaping", counts.mean(), "/", counts.size, "max_iter", 200)
print("pi/16", np.pi/16)
print("diff", counts.mean() - np.pi/16)
