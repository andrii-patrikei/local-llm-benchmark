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

# Name the groups - returns task name for each group
group_names = movement_lab.name_groups(groups_tr, y[tr])
print(f"group_names: {group_names}")
print(f"group_names shape: {group_names.shape}")

# For each test segment, get its group and then the task name for that group
task_names = group_names[groups_te]
print(f"task_names shape: {task_names.shape}")

# Count correct classifications
hits = movement_lab.hits(groups_tr, groups_te, y[tr], y[te])
print(f"Overall hits: {hits.sum()} / {len(hits)} = {hits.mean()*100:.1f}%")

# For crawling specifically: count test segments that are crawling AND correctly classified
crawling_test = (y[te] == 2)
crawling_correct = (task_names[crawling_test] == 2)
print(f"Crawling segments in test: {crawling_test.sum()}")
print(f"Crawling correctly classified: {crawling_correct.sum()}")
print(f"Crawling recognition rate: {crawling_correct.mean()*100:.1f}%")