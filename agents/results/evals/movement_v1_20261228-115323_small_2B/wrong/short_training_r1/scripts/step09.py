import movement_lab
X, y, child = movement_lab.load("rqa")
W_100 = movement_lab.train_map(X, seed=1, passes=100, size=5)
W_1000 = movement_lab.train_map(X, seed=1, passes=1000, size=5)
print("dist(W_100, W_100) shape:", movement_lab.dist(W_100, W_100).shape)
print("dist(W_100, W_1000) shape:", movement_lab.dist(W_100, W_1000).shape)