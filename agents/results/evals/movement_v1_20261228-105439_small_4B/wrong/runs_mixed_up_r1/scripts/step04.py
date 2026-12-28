import numpy as np
from movement_lab import robust_links, load, standardize, name_groups, folds

# Load autocorr data
X, y, child = load("autocorr")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"child shape: {child.shape}")
print(f"Number of children: {np.unique(child).size}")
print(f"Number of segments: {len(y)}")

# Check folds
seed = 0
k = 9
folds_out = folds(child, seed, k)
print(f"\nFolds lengths: {[len(f) for f in folds_out]}")
print(f"Total: {sum(len(f) for f in folds_out)}")

# Check one fold
tr = np.setdiff1d(np.arange(len(y)), folds_out[0])
te = folds_out[0]
print(f"\nFold 0: tr={len(tr)}, te={len(te)}")

# Standardize
X_tr, X_te = standardize(X[tr], X[te])
print(f"X_tr shape: {X_tr.shape}, X_te shape: {X_te.shape}")

# Train map
W = robust_links.__globals__['train_map'](X_tr, seed=0, size=5, passes=1000)
print(f"W shape: {W.shape}")

# Check lab
lab = robust_links.__globals__['read_links'](X_tr, W, seed=0)
print(f"lab shape: {lab.shape}")

# Check distance argmin
d = robust_links.__globals__['dist'](X_tr, W, True)
print(f"d shape: {d.shape}")
print(f"d argmin shape: {d.argmin(1).shape}")
print(f"d argmin sum: {d.argmin(1).sum()}")

# Try robust_links
groups_tr, groups_te = robust_links(X_tr, X_te, seed=0)
print(f"groups_tr shape: {groups_tr.shape}, groups_te shape: {groups_te.shape}")