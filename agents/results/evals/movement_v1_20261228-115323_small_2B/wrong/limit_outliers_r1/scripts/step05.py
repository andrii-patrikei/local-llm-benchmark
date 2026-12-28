import numpy as np

with np.load("movement_dev.npz") as f:
    print("Keys:", list(f.keys()))
    print("X shape:", f['X_movement_dev.npz'].shape)