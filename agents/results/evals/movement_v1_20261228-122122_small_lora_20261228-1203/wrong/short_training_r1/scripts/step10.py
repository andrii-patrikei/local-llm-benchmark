import sys, numpy as np
print('sys.path', sys.path[:5])
print('import movement_lab')
import movement_lab as ml
print('module file', ml.__file__)
print('load', ml.load)
print('SETS', ml.SETS)
# npz directly
X = np.load('movement_dev.npz')
print('npz keys', list(X.keys()))
print('X_rqa shape', X['X_rqa'].shape)
