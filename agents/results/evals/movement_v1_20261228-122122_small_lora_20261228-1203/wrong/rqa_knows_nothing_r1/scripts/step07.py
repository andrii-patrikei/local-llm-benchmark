import numpy as np
with np.load("movement_dev.npz") as f:
    print("keys", f.keys())
print("X_rqa shape", f["X_rqa"].shape, "y unique", np.unique(f["y"]))
print("child names", f["child"])