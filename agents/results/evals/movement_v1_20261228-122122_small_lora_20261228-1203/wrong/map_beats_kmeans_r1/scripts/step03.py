import movement_lab as ml, numpy as np
X, y, child = ml.load('rqa')
print('X', X.shape, 'y', y.shape, 'child', child)
print('folds', [len(ml.folds(child, i)) for i in range(5)])
for seed in [1,2,3]:
    print('score', seed, 'robust', ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(seed,)))
    print('kmeans', seed, 'kmeans_7', ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(seed,)))
print('baseline mean', np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))))
