import movement_lab
import numpy as np

# Load spectr data
X, y, child = movement_lab.load("spectr")
print(f"Shape: {X.shape}, children: {len(np.unique(child))}")

# The baseline score function uses folds and processes all sets
# Let me verify by computing the score for robust_map on spectr with seed 1

seed = 1
k = 9
folds = movement_lab.folds(child, seed, k)

# Get the test fold for seed 1
te = folds[0]
tr = np.concatenate([f for i, f in enumerate(folds) if i != 0])

print(f"Train size: {len(tr)}, Test size: {len(te)}")
print(f"Train crawling: {(y[tr] == 2).sum()}, Test crawling: {(y[te] == 2).sum()}")

# Run robust_map
groups_tr, groups_te = movement_lab.robust_map(X[tr], X[te], seed)

# Name the groups
group_names = movement_lab.name_groups(groups_tr, y[tr])
task_names = group_names[groups_te]

# Count hits
hits = movement_lab.hits(groups_tr, groups_te, y[tr], y[te])
print(f"Overall hits: {hits.sum()} / {len(hits)} = {hits.mean()*100:.1f}%")
print(f"Task distribution in test: {np.bincount(y[te])}")
print(f"Task distribution in classification: {np.bincount(task_names)}")