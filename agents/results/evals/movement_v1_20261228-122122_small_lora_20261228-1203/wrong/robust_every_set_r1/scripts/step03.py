import numpy as np
import movement_lab as ml
SEEDS = np.arange(5)
for name in ['robust_map', 'classical_map']:
    r = np.empty((len(SEEDS), len(SETS)))
    c = np.empty((len(SEEDS), len(SETS)))
    for s in SETS:
        X,y,_ = ml.load(s)
        tr = np.setdiff1d(np.arange(len(y)), np.arange(len(SEEDS)))
        cluster = ml.score(ml.robust_map(ml.standardize(X[tr], ml.standardize(X[np.arange(len(SEEDS)), s]), seed=s)), sets=[s], seeds=SEEDS, k=9)
        W = ml.train_map(ml.standardize(X[tr], X[np.arange(len(SEEDS)), s]), seed=s, robust=False)
        lab = ml.read_prototypes(W, False)
        cluster = ml.score(ml.classical_map(ml.standardize(X[tr], X[np.arange(len(SEEDS)), s]), seed=s), sets=[s], seeds=SEEDS, k=9)
        r[s] = float(np.mean(cluster['accuracy']))
        c[s] = float(np.mean(cluster['mean']))
    RESULTS[name] = (r, c)
    print(name, f"robust mean {r.mean():.4f} classical mean {c.mean():.4f} diff={r.mean()-c.mean():.4f} "
          f"n>0 {int((r>0).sum())} n=0 {int((r==c).sum())} n<r {int((r<c).sum())} "
          f"se robust {r.std(ddof=1)/np.sqrt(len(r)):.4f} se classical {c.std(ddof=1)/np.sqrt(len(c)):.4f}")
print("paired diff robust-classical:", np.mean(np.diff(np.array(RESULTS['robust_map'][0]), axis=0)),
      f"min {np.min(np.diff(np.array(RESULTS['robust_map'][0]), axis=0))} max {np.max(np.diff(np.array(RESULTS['robust_map'][0]), axis=0)))}")
