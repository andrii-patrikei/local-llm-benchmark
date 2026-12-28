import movement_lab as ml, numpy as np
X,y,_ = ml.load('spectr')
te_base = ml.folds(_,0,9)[0]
def prop_fold(seed, k=9):
    tr = np.setdiff1d(np.arange(len(y)), te_base)
    gte = te_base
    lab, _ = ml.robust_map(X[tr], X[gte], seed)
    gtr, gte = np.asarray(lab), np.asarray(lab)
    name = ml.name_groups(gtr, y[tr])
    hits = (name[gte]==y[te_base]).astype(float)
    prop = hits.sum() / hits.size
    return prop, name, gte
results=[]
for seed in range(10):
    p,name,gte = prop_fold(seed)
    results.append(p)
    print(f"seed {seed}: craw_prop={p:.4f} total_test={gte.size} hits_craw={(name==2).sum()}/{gte.size}")
print("mean craw_prop", np.mean(results), "sd", np.std(results, ddof=1), "min", np.min(results), "max", np.max(results))
print("seeds >0.95:", sum(1 for r in results if r>0.95), "of 10")
accs=[]
for seed in range(10):
    acc,_,_ = prop_fold(seed)
    accs.append(acc)
print("overall accuracy mean", np.mean(accs), "sd", np.std(accs, ddof=1))
