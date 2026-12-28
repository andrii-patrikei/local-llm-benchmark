import movement_lab as ml, numpy as np
print('type', type(ml.score))
print('robust seed1', ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,)))
print('kmeans seed1', ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,)))
