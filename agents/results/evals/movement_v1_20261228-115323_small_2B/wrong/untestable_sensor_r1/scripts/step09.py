import numpy as np

# Load data with different feature sets
for name in ["rqa", "autocorr", "spectr", "mix", "tsfresh"]:
    X, y, child = np.load("movement_dev.npz")["X_" + name], np.load("movement_dev.npz")["y"], np.load("movement_dev.npz")["child"]
    print(f"{name}: X shape={X.shape}, y={y.shape}, child={child.shape}")