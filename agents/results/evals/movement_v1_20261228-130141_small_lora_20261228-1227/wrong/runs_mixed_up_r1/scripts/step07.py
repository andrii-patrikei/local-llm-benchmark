import numpy as np, movement_lab as ml
X, y, child = ml.load('autocorr')
running = np.array([1,3,4])
gtr, gte = ml.robust_links(X, X, 0)
print('equal', np.array_equal(gtr, gte), 'diff', np.sum(gte!=gtr))
names = ml.name_groups(gte, y)
pred_run = names[running]
true_run = y[running]
print('pred_run[:10]', pred_run[:10], 'true_run[:10]', true_run[:10])
mask = np.isin(true_run, running) & np.isin(pred_run, running) & (pred_run != true_run)
print('mask sum', int(np.sum(mask)), 'mask bool sum', int(np.sum(mask.astype(bool))))
print('where mask true', np.where(mask)[:5])
