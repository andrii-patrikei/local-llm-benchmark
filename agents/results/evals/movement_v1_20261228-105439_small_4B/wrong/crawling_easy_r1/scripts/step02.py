import movement_lab
import numpy as np

# Load spectr data
X, y, child = movement_lab.load("spectr")
print(f"Shape: {X.shape}, unique tasks: {np.unique(y)}, children: {np.unique(child)}")

# Get task indices (1-based, crawling is task 2)
crawling_mask = (y == 2)
print(f"Crawling segments: {crawling_mask.sum()} / {len(y)}")

# Use folds to get train/test splits
seed = 1
k = 9
folds = movement_lab.folds(child, seed, k)
print(f"Number of folds: {len(folds)}, fold sizes: {[len(f) for f in folds]}")

# Test on fold 0 (which is a new child's data)
te = folds[0]
tr = np.concatenate([f for i, f in enumerate(folds) if i != 0])
print(f"Train size: {len(tr)}, Test size: {len(te)}")

# Run robust_map
groups_tr, groups_te = movement_lab.robust_map(X[tr], X[te], seed)

# Name the groups
task_names = movement_lab.name_groups(groups_te, y[te])
print(f"Task names assigned to groups: {np.bincount(task_names)}")

# Count correct classifications
hits = movement_lab.hits(groups_tr, groups_te, y[tr], y[te])
print(f"Overall hits: {hits.sum()} / {len(hits)} = {hits.mean()*100:.1f}%")

# For crawling specifically: count test segments that are crawling AND correctly classified
crawling_test = (y[te] == 2)
crawling_correct = (task_names[crawling_test] == 2)
print(f"Crawling segments in test: {crawling_test.sum()}")
print(f"Crawling correctly classified: {crawling_correct.sum()}")
print(f"Crawling recognition rate: {crawling_correct.mean()*100:.1f}%")