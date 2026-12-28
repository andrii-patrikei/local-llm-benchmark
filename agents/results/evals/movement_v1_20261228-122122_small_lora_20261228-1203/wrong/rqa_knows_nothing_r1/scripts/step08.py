import numpy as np
with np.load("movement_dev.npz") as f:
    print([k for k in f.keys()])
    print("X_rqa shape", f["X_rqa"].shape)
    print("y unique", np.unique(f["y"]))
    print("child names", f["child"])