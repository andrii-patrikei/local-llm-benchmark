import movement_lab as ml, numpy as np
X,y,_ = ml.load('spectr')
def prop_fold(seed):
    tr = np.setdiff1d(np.arange(len(y)), ml.folds(_,0,9)[0])
    gte = ml.folds(_,0,9)[0]
    lab,_ = ml.robust_map(X[tr], X[gte], seed)
    name = ml.name_groups(lab, y[tr])
    hits = (name==y[gte]).astype(float)
    prop = hits.sum()/hits.size
    craw = (name==2).sum()
    print(f"seed {seed}: craw_prop={prop:.4f} craw_hits={craw}/{gte.size} total_hits={hits.sum()}/{gte.size} acc={prop:.4f}")
    return prop
results=[prop_fold(seed) for seed in range(10)]
print("mean", np.mean(results), "sd", np.std(results, ddof=1), "min", np.min(results), "max", np.max(results))
print(">0.95 count", sum(1 for r in results if r>0.95), "of 10")
print("all >=0.95?", all(r>=0.95 for r in results))
