import numpy as np
from movement_lab import robust_links, score, load, standardize, name_groups, hits, folds, TASKS

# Test robust_links on autocorr set with 5 seeds
sets = ("autocorr",)
seeds = range(5)
k = 9  # folds per seed

# Load autocorr data
X, y, child = load("autocorr")

results = {}
for seed in seeds:
    print(f"\n=== Seed {seed} ===")
    for fold_idx in range(k):
        # Get training and test indices
        tr = np.setdiff1d(np.arange(len(y)), folds(child, seed, k)[fold_idx])
        te = folds(child, seed, k)[fold_idx]
        
        # Standardize
        X_tr, X_te = standardize(X[tr], X[te])
        
        # Run robust_links
        groups_tr, groups_te = robust_links(X_tr, X_te, seed)
        
        # Get predictions
        pred_te = name_groups(groups_te, y[te])
        true_te = y[te]
        
        # Compute accuracy
        accuracy = hits(groups_te, groups_te, y[tr], y[te]).mean() if len(groups_te) > 0 else 0
        
        # Analyze mistakes
        mistakes = pred_te != true_te
        if mistakes.any():
            # True tasks that are running tasks: 1, 3, 4
            running_true = true_te[mistakes] in [1, 3, 4]
            # Predicted tasks that are running tasks: 1, 3, 4
            running_pred = pred_te[mistakes] in [1, 3, 4]
            # Running true for another running (different)
            running_for_another = (running_true & running_pred) & (true_te[mistakes] != pred_te[mistakes])
            
            print(f"  Fold {fold_idx}: accuracy={accuracy:.4f}")
            print(f"    Total mistakes: {mistakes.sum()}")
            if mistakes.sum() > 0:
                print(f"    Running true: {running_true.sum()}")
                print(f"    Running pred: {running_pred.sum()}")
                print(f"    Running true -> running another: {running_for_another.sum()}")
                if mistakes.sum() > 0:
                    ratio = running_for_another.sum() / mistakes.sum()
                    print(f"    Ratio: {ratio:.4f} (should be > 0.5)")
        else:
            print(f"  Fold {fold_idx}: accuracy={accuracy:.4f}, no mistakes")
            
        results[seed] = results.get(seed, {})
        results[seed][f"fold_{fold_idx}"] = accuracy

print("\n=== Summary ===")
total_mistakes = 0
running_for_another = 0
for seed in seeds:
    for fold_idx, acc in results[seed].items():
        # Re-run to get mistakes
        tr = np.setdiff1d(np.arange(len(y)), folds(child, int(seed), k)[int(fold_idx)])
        te = folds(child, int(seed), k)[int(fold_idx)]
        X_tr, X_te = standardize(X[tr], X[te])
        groups_tr, groups_te = robust_links(X_tr, X_te, int(seed))
        pred_te = name_groups(groups_te, y[te])
        true_te = y[te]
        mistakes = pred_te != true_te
        running_true = true_te[mistakes] in [1, 3, 4]
        running_pred = pred_te[mistakes] in [1, 3, 4]
        running_for_another_mistakes = (running_true & running_pred) & (true_te[mistakes] != pred_te[mistakes])
        total_mistakes += mistakes.sum()
        running_for_another += running_for_another_mistakes.sum()

print(f"Total mistakes: {total_mistakes}")
print(f"Running true -> running another: {running_for_another}")
if total_mistakes > 0:
    print(f"Ratio: {running_for_another / total_mistakes:.4f}")
    print(f"Hypothesis: more than half? {running_for_another / total_mistakes > 0.5}")