import numpy as np

with np.load("movement_dev.npz") as f:
    print("Keys:", list(f.keys()))
    print("Number of files:", len(f.keys))
    
    # Get one file to understand structure
    for key in f.keys:
        if key != 'X_rqa':
            print(f"{key}: {f[key].shape}")