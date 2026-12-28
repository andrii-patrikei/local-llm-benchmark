import movement_lab as ml, numpy as np
print('npz keys', list(np.load('movement_dev.npz').keys()))
X, y, child = ml.load('movement_dev.npz')
print('shapes', X.shape, y.shape, child)
print('baseline robust_map seeds(1)', ml.score(ml.robust_map, seeds=(1,)))
print('robust_links passes1000 seeds(1)', ml.score(ml.robust_links, seeds=(1,), passes=1000))
print('robust_links passes100 seeds(1)', ml.score(ml.robust_links, seeds=(1,), passes=100))
