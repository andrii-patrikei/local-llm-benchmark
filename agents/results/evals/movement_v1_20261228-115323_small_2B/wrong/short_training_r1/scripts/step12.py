import movement_lab
X, y, child = movement_lab.load("rqa")

# Check if train_map is returning 2D
W_100 = movement_lab.train_map(X, seed=1, passes=100, size=5)
print("W_100 shape:", W_100.shape, "dtype:", W_100.dtype)
print("W_100:\n", W_100)

W_1000 = movement_lab.train_map(X, seed=1, passes=1000, size=5)
print("W_1000 shape:", W_1000.shape, "dtype:", W_1000.dtype)
print("W_1000:\n", W_1000)