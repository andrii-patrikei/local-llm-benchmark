import movement_lab as ml, numpy as np
X, y, child = ml.load('rqa')
seeds=list(range(5))
for seed in seeds:
    print('seed', seed, 'robust mean', np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(seed,))))
print('seed1 robust', np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))))
print('seed1 kmeans', np.mean(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))))
print('seed1 diff', np.mean(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))) - np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))))
