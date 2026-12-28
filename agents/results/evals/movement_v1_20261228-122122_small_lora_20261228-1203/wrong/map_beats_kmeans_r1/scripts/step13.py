import movement_lab as ml, numpy as np
print('keys', type(ml.score), ml.score.keys())
print('robust', ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,)))
print('kmeans', ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,)))
print('diff mean', np.mean(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))) - np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))))
print('paired diffs', [np.mean(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(i,))) - np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(i,))) for i in range(5)])
