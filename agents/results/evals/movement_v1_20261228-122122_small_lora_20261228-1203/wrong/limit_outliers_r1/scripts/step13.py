import numpy as np, os
print([x for x in dir(np) if 'load' in x.lower()])
print(os.listdir("."))
print(os.path.exists("movement_dev.npz"))
print(os.path.exists("data/movement_dev.npz"))
with np.load("movement_dev.npz") as f:
    print(f.keys())
    print(f"X keys", f["X"].keys())
    print(f"X[0] shape", f["X"][0].shape)
    print(f"y shape", f["y"].shape)
    print(f"child keys", f["child"].keys())
    print(f"X[0] first 3", f["X"][0][:3])
