import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
def sep_metric(W,X,y):
    # purity for vs+virginica only, excluding setosa
    d2=sl.distances(X,W)
    assign=np.argmin(d2,axis=1)
    mask=y!='setosa'
    vals=assign[mask]; yv=y[mask]
    if len(set(yv))==1: return 1.0
    counts=np.bincount(vals, minlength=2)
    return (counts[0]+counts[1])/len(vals) if len(vals)>0 else 0.0
# baseline 200 seeds
Ws=sl.train_many(Xz, np.arange(200))
eb=sl.evaluate_many(Xz,Ws,y,8,5)
print("baseline purity", eb['purity'].mean(), "te", eb['te'].mean(), "qe", eb['qe'].mean())
print("vs/virginia purity", [sep_metric(W,X,y) for W in Ws])
# one-hot augmentation: 3 columns, init=data
Xaug=np.hstack([Xz, np.eye(3)]).astype(float)
Ws_aug=sl.train_many(Xaug, np.arange(200))
eb_aug=sl.evaluate_many(Xaug,Ws_aug,y,8,5)
print("aug purity", eb_aug['purity'].mean(), "te", eb_aug['te'].mean(), "qe", eb_aug['qe'].mean())
print("aug vs/virginia purity", [sep_metric(W,Xaug,y) for W in Ws_aug])
# binary proxy: feature = 1 if versicolor else 0 (only vs/virginica, setosa=0)
Xbin=np.column_stack([Xz, (y=='versicolor').astype(float)])
Ws_bin=sl.train_many(Xbin, np.arange(200))
print("bin purity", eb['purity'].mean(), "aug vs/virginia purity for bin", [sep_metric(W,Xbin,y) for W in Ws_bin])
