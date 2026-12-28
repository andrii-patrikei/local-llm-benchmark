import movement_lab as ml, numpy as np
X, y, child = ml.load('rqa')
Z, W = ml.robust_map(X, seed=1)
print('Z', Z.shape, 'W', W.shape)
a = ml.robust_links(Z, W, 1)
b = ml.robust_links(Z, W, 1, size=12)
print('seed1 5x5', a.sum(), '12x12', b.sum(), 'diff', b.sum()-a.sum())
print('5x5 mean', a.mean(), '12x12 mean', b.mean(), 'paired diff mean', (b.sum()-a.sum()).mean())
print('paired diff mean', (b.sum()-a.sum()).mean(), 'se', (b.sum()-a.sum()).std(ddof=1)/np.sqrt(len(a)), 'frac12>5', np.mean((b.sum()-a.sum())>0), 'frac12<5', np.mean((b.sum()-a.sum())<0))
