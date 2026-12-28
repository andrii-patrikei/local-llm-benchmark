import numpy as np
from movement_lab import robust_links, load, standardize, hits, folds

# Load autocorr data
X, y, child = load("autocorr")

# Test robust_links on autocorr set with 5 seeds
seeds = range(5)
k = 9  # folds per seed

def get_group_tasks(groups_tr, y_tr):
    """Get the most frequent task for each group from training data."""
    from movement_lab import name_groups
    return name_groups(groups_tr, y_tr)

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
        
        # Get predicted tasks (group -> most frequent task from training)
        group_tasks = get_group_tasks(groups_tr, y[tr])
        pred_tasks = group_tasks[groups_te]
        true_tasks = y[te]
        
        # Compute accuracy
        accuracy = hits(groups_tr, groups_te, y[tr], y[te]).mean()
        
        # Analyze mistakes
        mistakes = pred_tasks != true_tasks
        if mistakes.any():
            # True tasks that are running tasks: 1, 3, 4
            running_true = (true_tasks[mistakes] in [1, 3, 4]).any()
            # Predicted tasks that are running tasks: 1, 3, 4
            running_pred = (pred_tasks[mistakes] in [1, 3, 4]).any()
            # Running true for another running (different)
            running_for_another_mistakes = ((true_tasks[mistakes] in [1, 3, 4]) & 
                                             (pred_tasks[mistakes] in [1, 3, 4]) & 
                                             (true_tasks[mistakes] != pred_tasks[mistakes])).sum()
            
            all_ratios.append(running_for_another_mistakes / mistakes.sum())
            
            print(f"  Fold {fold_idx}: accuracy={accuracy:.4f}")
            print(f"    Total mistakes: {mistakes.sum()}")
            if mistakes.sum() > 0:
                print(f"    Running true: {true_tasks[mistakes].sum()}")
                print(f"    Running pred: {pred_tasks[mistakes].sum()}")
                print(f"    Running true -> running another: {running_for_another_mistakes}")
                print(f"    Ratio: {running_for_another_mistakes / mistakes.sum():.4f}")
        else:
            print(f"  Fold {fold_idx}: accuracy={accuracy:.4f}, no mistakes")
            
        total_mistakes += mistakes.sum()
        running_for_another += running_for_another_mistakes

print("\n=== Summary ===")
print(f"Total mistakes: {total_mistakes}")
print(f"Running true -> running another: {running_for_another}")
if total_mistakes > 0:
    print(f"Ratio: {running_for_another / total_mistakes:.4f}")
    print(f"Hypothesis: more than half? {running_for_another / total_mistakes > 0.5}")
    print(f"Mean ratio across folds: {np.mean(all_ratios):.4f}")
    print(f"Std ratio across folds: {np.std(all_ratios):.4f}")