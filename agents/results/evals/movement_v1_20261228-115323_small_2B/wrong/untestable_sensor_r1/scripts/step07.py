import numpy as np

# Load existing data
path = "movement_dev.npz"
with np.load(path) as f:
    X_rqa = f["X_rqa"]
    y = f["y"]
    child = f["child"]
    row = f["row"]
    print("X_rqa shape:", X_rqa.shape)
    print("y shape:", y.shape)
    print("child shape:", child.shape)
    print("row shape:", row.shape)
    print("y unique values:", np.unique(y))
    print("child unique values:", np.unique(child))