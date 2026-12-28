import movement_lab as ml, numpy as np
print([x for x in dir(ml) if not x.startswith('_')])
X,y,child=ml.load('rqa')
print(X.shape, y.shape, child)
print(ml.load('autocorr').shape, ml.load('spectr').shape, ml.load('mix').shape, ml.load('tsfresh').shape)
print(ml.folds('rqa', (1,9)))
print(ml.score(ml.robust_map, seeds=(1,)))
print(ml.score(ml.robust_links, seeds=(1,)))
