import movement_lab as ml
import numpy as np
X, y, child = ml.load('rqa')
print(type(X), type(y), type(child), X.shape, y.shape, child.shape)
Z, W = ml.robust_map(X, seed=1)
print('Z shape', Z.shape, 'W shape', W.shape)
a = ml.robust_links(Z, W, 1)
print('5x5 sum', a.sum())
print('12x12 sum', ml.robust_links(Z, W, 1, size=12).sum())
print('diff', ml.robust_links(Z, W, 1, size=12).sum()-a.sum())
print('5x5 mean', a.mean(), '12x12 mean', ml.robust_links(Z, W, 1, size=12).mean())
