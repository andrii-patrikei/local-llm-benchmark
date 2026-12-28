import numpy as np
from movement_lab import robust_links, load, standardize, name_groups, hits, folds, TASKS

# Load autocorr data
X, y, child = load("autocorr")

# Test robust_links on autocorr set with 5 seeds
seeds = range(5)
k = 9  # folds per seed

def get_pred_tasks(groups, y):
    """Map group assignments to task names using training data."""
    # For each group, find the most frequent task
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    pred_tasks = T[:, 1:].argmax(1) + 1
    return pred_tasks

total_mistakes = 0
running_for_another = 0
all_ratios = []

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
        
        # Get predicted tasks
        pred_tasks = get_pred_tasks(groups_te, y[tr])
        true_tasks = y[te]
        
        # Compute accuracy
        accuracy = hits(groups_tr, groups_te, y[tr], y[te]).mean()
        
        # Analyze mistakes
        mistakes = pred_tasks != true_tasks
        if mistakes.any():
            # True tasks that are running tasks: 1, 3, 4
            running_true = true_tasks[mistakes] in [1, 3, 4]
            # Predicted tasks that are running tasks: 1, 3, 4
            running_pred = pred_tasks[mistakes] in [1, 3, 4]
            # Running true for another running (different)
            running_for_another_mistakes = (running_true & running_pred) & (true_tasks[mistakes] != pred_tasks[mistakes])
            
            all_ratios.append(running_for_another_mistakes.sum() / mistakes.sum())
            
            print(f"  Fold {fold_idx}: accuracy={accuracy:.4f}")
            print(f"    Total mistakes: {mistakes.sum()}")
            if mistakes.sum() > 0:
                print(f"    Running true: {running_true.sum()}")
                print(f"    Running pred: {running_pred.sum()}")
                print(f"    Running true -> running another: {running_for_another_mistakes.sum()}")
                print(f"    Ratio: {running_for_another_mistakes.sum() / mistakes.sum():.4f}")
        else:
            print(f"  Fold {fold_idx}: accuracy={accuracy:.4f}, no mistakes")
            
        total_mistakes += mistakes.sum()
        running_for_another += running_for_another_mistakes.sum()

print("\n=== Summary ===")
print(f"Total mistakes: {total_mistakes}")
print(f"Running true -> running another: {running_for_another}")
if total_mistakes > 0:
    print(f"Ratio: {running_for_another / total_mistakes:.4f}")
    print(f"Hypothesis: more than half? {running_for_another / total_mistakes > 0.5}")
    print(f"Mean ratio across folds: {np.mean(all_ratios):.4f}")
    print(f"Std ratio across folds: {np.std(all_ratios):.4f}")