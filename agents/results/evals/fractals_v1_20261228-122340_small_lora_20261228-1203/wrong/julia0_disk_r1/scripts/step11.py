import fractal_lab as fl
import numpy as np
z0 = np.array([0.0, 0.0])
print(fl.escape_grid(z0, 0.0, 200, 0.0, max_iter=200, dtype=np.float64))
