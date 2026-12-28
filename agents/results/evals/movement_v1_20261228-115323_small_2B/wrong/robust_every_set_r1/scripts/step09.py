import numpy as np
import os

# Check the npz file
path = "movement_dev.npz"
with np.load(path) as f:
    print("Keys in npz file:")
    for key in f.keys():
        print(f"  {key}")