import movement_lab
X, y, child = movement_lab.load("rqa")
W_100 = movement_lab.train_map(X, seed=1, passes=100, size=5)
W_1000 = movement_lab.train_map(X, seed=1, passes=1000, size=5)
lab_100 = movement_lab.read_prototypes(W_100, False)
lab_1000 = movement_lab.read_prototypes(W_1000, False)
print("lab_100 shape:", lab_100.shape)
print("lab_1000 shape:", lab_1000.shape)