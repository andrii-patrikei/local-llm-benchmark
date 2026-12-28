import movement_lab as ml, numpy as np
print(ml.load('movement_dev.npz'))
print(ml.score(ml.robust_map, seeds=(1,)))
print('shapes', np.shape(ml.load('movement_dev.npz')['X_rqa']))
