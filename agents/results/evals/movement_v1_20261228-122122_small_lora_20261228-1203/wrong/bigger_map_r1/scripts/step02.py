import movement_lab as ml
import numpy as np
print('train_map', ml.train_map.__doc__[:2000])
print('robust_links', ml.robust_links.__doc__[:2000])
X, y, child = ml.load('rqa')
print('X', X.shape, 'y', y.shape)
print('folds', len(ml.folds(child, 1, k=9)))
Z, W = ml.robust_map(X, seed=1)
print('robust_map Z', Z.shape, 'W', W.shape)
Z, W = ml.robust_map(X, seed=1, size=12)
print('robust_links size12 Z', Z.shape, 'W', W.shape)
print('folds12', len(ml.folds(child, 1, k=9)))
# compare on same seeds 1..5
for size in [5, 12]:
    for seed in range(1, 6):
        a = ml.robust_links(Z, W, seed)
        b = ml.robust_links(Z, W, seed, size=size)
        print(f'seed {seed} size={size} 5x5={a.sum()} 12x12={b.sum()} diff={b.sum()-a.sum()}')
# paired per seed diff
diff = np.array([b.sum()-a.sum() for a,b in zip(ml.robust_links(Z, W, 1), ml.robust_links(Z, W, 1, size=12))])
print('paired diff mean', diff.mean(), 'se', diff.std(ddof=1)/np.sqrt(len(diff)), 'median', np.median(diff), 'frac 12>5', np.mean(diff>0), 'frac 12<5', np.mean(diff<0))
print('5x5 mean', a.mean(), '12x12 mean', b.mean(), 'paired diff mean', diff.mean())
