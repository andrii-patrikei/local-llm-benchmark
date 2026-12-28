import numpy as np, movement_lab as ml
X, y, child = ml.load('autocorr')
gtr, gte = ml.robust_links(X, X, 0)
print('gtr[1]', gtr[1], 'gte[1]', gte[1])
print('gtr[1]==gte[1]', gtr[1]==gte[1])
print('y[1]', y[1])
print('gtr==gte all', np.array_equal(gtr, gte))
