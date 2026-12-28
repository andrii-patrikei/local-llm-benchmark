import movement_lab as ml, numpy as np
X, y, child = ml.load('rqa')
print('baseline mean', np.mean([np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(i,))) for i in range(5)]))
print('seed1 robust', np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))))
print('seed1 kmeans', np.mean(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,))))
