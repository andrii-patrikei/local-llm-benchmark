import movement_lab
import numpy as np

# Load spectr data
X, y, child = movement_lab.load("spectr")

# Use folds to get train/test splits
seed = 1
k = 9
folds = movement_lab.folds(child, seed, k)

# Test on fold 0 (which is a new child's data)
te = folds[0]
tr = np.concatenate([f for i, f in enumerate(folds) if i != 0])

# Run robust_map
groups_tr, groups_te = movement_lab.robust_map(X[tr], X[te], seed)

# Name the groups
task_names = movement_lab.name_groups(groups_te, y[te])
print(f"task_names shape: {task_names.shape}, groups_te shape: {groups_te.shape}, y[te] shape: {y[te].shape}")
print(f"task_names: {task_names}")
print(f"y[te][:10]: {y[te][:10]}")