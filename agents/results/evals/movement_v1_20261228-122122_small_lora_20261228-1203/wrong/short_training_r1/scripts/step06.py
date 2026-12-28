import os, movement_lab as ml, numpy as np
print(os.getcwd(), os.listdir('.'))
X = np.load('movement_dev.npz')['X_rqa']
print('X_rqa', X.shape, 'y', X['y'].shape)
print('score robust_map seeds(1)', ml.score(ml.robust_map, seeds=(1,)))
print('score robust_links passes1000 seeds(1)', ml.score(ml.robust_links, seeds=(1,), passes=1000))
print('score robust_links passes100 seeds(1)', ml.score(ml.robust_links, seeds=(1,), passes=100))
