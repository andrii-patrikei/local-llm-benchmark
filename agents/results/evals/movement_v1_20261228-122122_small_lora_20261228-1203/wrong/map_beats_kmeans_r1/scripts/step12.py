import movement_lab as ml
print('keys', ml.score.keys())
print('robust seed0', ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(0,)))
print('kmeans seed0', ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(0,)))
