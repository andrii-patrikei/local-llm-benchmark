import numpy as np
with np.load("movement_dev.npz") as f:
    print("keys", f.keys())
print(f["X_movement_dev.npz"].shape)