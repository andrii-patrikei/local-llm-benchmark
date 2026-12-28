import movement_lab as ml, inspect, numpy as np
print("score sig:", inspect.signature(ml.score))
print("robust_links sig:", inspect.signature(ml.robust_links))
print("train_map sig:", inspect.signature(ml.train_map))
# test passes=100 via train_map directly
X, y, child = ml.load("rqa")
print("X shape", X.shape)
W1 = ml.train_map(X, 0, passes=1000)
W2 = ml.train_map(X, 0, passes=100)
print("W1 shape", W1.shape, "W2 shape", W2.shape)
print("W1==W2", np.array_equal(W1, W2))
