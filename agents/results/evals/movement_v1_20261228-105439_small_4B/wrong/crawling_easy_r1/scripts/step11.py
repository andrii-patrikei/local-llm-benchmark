import movement_lab
import numpy as np

# Load spectr data
X, y, child = movement_lab.load("spectr")
seed = 1
k = 9
folds = movement_lab.folds(child, seed, k)

# Compute accuracy for each fold with standardization
accuracies = []
for i in range(len(folds)):
    te = folds[i]
    tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
    
    X_tr_std, X_te_std = movement_lab.standardize(X[tr], X[te])
    
    groups_tr, groups_te = movement_lab.robust_map(X_tr_std, X_te_std, seed)
    group_names = movement_lab.name_groups(groups_tr, y[tr])
    task_names = group_names[groups_te]
    
    hits = movement_lab.hits(groups_tr, groups_te, y[tr], y[te])
    accuracies.append(hits.mean())
    print(f"Fold {i}: {hits.mean()*100:.1f}%")

print(f"\nMean accuracy: {np.mean(accuracies)*100:.1f}%")
print(f"Std: {np.std(accuracies)*100:.1f}%")