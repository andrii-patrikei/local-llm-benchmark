import movement_lab as ml
print('score keys', ml.score.keys())
print('robust seed1', ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,)))
print('kmeans seed1', ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(1,)))
