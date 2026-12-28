import movement_lab as ml, numpy as np
X, y, child = ml.load('rqa')
for seed in [0,1,2,3,4]:
    r=np.sum(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(seed,))) / 5
    k=np.sum(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(seed,))) / 5
    d=k-r
    print('seed', seed, 'robust', r, 'kmeans', k, 'diff', d, 'diff>=2?', d>=2.0)
print('paired diff mean', np.mean(np.array([d for _,r,k in zip([0,1,2,3,4],r,k)])), 'paired diff std', np.std(np.array([d for _,r,k in zip([0,1,2,3,4],r,k)])))
print('seed0 diff', np.mean(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(0,))) - np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(0,))))
print('seed4 diff', np.mean(ml.score(ml.kmeans_7, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(4,))) - np.mean(ml.score(ml.robust_map, ('rqa','autocorr','spectr','mix','tsfresh'), seeds=(4,))))
