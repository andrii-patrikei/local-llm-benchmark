import movement_lab as ml, numpy as np
print('keys', list(ml.load('movement_dev.npz').keys()))
print('X_rqa', ml.load('movement_dev.npz')['X_rqa'].shape, 'y', ml.load('movement_dev.npz')['y'].shape)
print('score robust_map seeds (1)', ml.score(ml.robust_map, seeds=(1,)))
print('score robust_links passes1000 seeds(1)', ml.score(ml.robust_links, seeds=(1,), passes=1000))
print('score robust_links passes100 seeds(1)', ml.score(ml.robust_links, seeds=(1,), passes=100))
