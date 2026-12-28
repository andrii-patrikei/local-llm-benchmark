import movement_lab

# Try loading with explicit path
X, y, child = movement_lab.load("movement_dev.npz")
print(f"Loaded: X shape = {X.shape}")
print(f"Keys in npz: {X.keys()}")