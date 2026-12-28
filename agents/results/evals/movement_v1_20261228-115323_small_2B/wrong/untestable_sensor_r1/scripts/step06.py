import numpy as np

# Load existing data
path = "movement_dev.npz"
with np.load(path) as f:
    print("Keys:", list(f.keys()))