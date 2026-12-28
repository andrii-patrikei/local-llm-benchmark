import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
def sep_metric(W,X,y):
    d2=sl.distances(X,W); assign=np.argmin(d2,axis=1)
    mask=y!='setosa'; vals=assign[mask]; yv=y[mask]
    if len(set(yv))==1: return 1.0
    counts=np.bincount(vals, minlength=2)
    return (counts[0]+counts[1])/len(vals) if len(vals)>0 else 0.0
Ws=sl.train_many(Xz, np.arange(200))
eb=sl.evaluate_many(Xz,Ws,y,8,5)
print("baseline purity", eb['purity'].mean(), "te", eb['te'].mean(), "qe", eb['qe'].mean())
print("vs/virginia purity baseline mean", np.mean([sep_metric(W,X,y) for W in Ws]))
# One-hot: 150 rows, each row repeated 150 times? Use np.tile(np.eye(3),(150,1))
Xaug=np.hstack([Xz, np.tile(np.eye(3),(150,1))]).astype(float)
print("Xaug shape", Xaug.shape)
Ws_aug=sl.train_many(Xaug, np.arange(200))
eb_aug=sl.evaluate_many(Xaug,Ws_aug,y,8,5)
print("aug purity", eb_aug['purity'].mean(), "te", eb_aug['te'].mean(), "qe", eb_aug['qe'].mean())
print("vs/virginia purity aug mean", np.mean([sep_metric(W,Xaug,y) for W in Ws_aug]))
Xbin=np.column_stack([Xz, (y=='versicolor').astype(float)])
Ws_bin=sl.train_many(Xbin, np.arange(200))
print("bin purity", eb['purity'].mean(), "vs/virginia purity bin mean", np.mean([sep_metric(W,Xbin,y) for W in Ws_bin]))
