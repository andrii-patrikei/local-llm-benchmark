import fractal_lab as fl
import numpy as np
z0 = np.array([0.0, 0.0])
counts = fl.escape_grid(z0, 0.0, 200, 0.0, np.float64)
print("share", counts.mean(), "/", counts.size)
print("pi/16", np.pi/16)
print("diff", counts.mean() - np.pi/16)
