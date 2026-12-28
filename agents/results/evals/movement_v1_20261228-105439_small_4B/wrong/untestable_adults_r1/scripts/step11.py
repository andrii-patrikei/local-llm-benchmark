import movement_lab as ml
import numpy as np

# Let me test the hypothesis as: "Groups trained on one feature set can also classify using another feature set"
# This interprets "adults" as "other feature sets"

# Test: Train on rqa, test on tsfresh
# First, let me understand how score() works - it uses folds to split data
# I need to manually implement this to test cross-feature-set generalization

def train_and_test(Xtr, Xte, ytr, yte, method, seed):
    """Train on Xtr, test on Xte using method."""
    # Use the method to cluster
    groups_tr, groups_te = method(Xtr, Xte, seed)
    
    # Score the test set
    def name_groups(groups, y):
        T = np.zeros((int(max(groups)) + 1, 8), int)
        np.add.at(T, (groups, y), 1)
        return T[:, 1:].argmax(1) + 1
    
    def hits(gtr, gte, ytr, yte):
        gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
        name = np.append(name_groups(gtr, ytr), np.zeros(7, int))
        return name[np.minimum(gte, len(name) - 1)] == yte
    
    return hits(groups_tr, groups_te, ytr, yte)

# Test cross-feature-set generalization
print("Testing cross-feature-set generalization:")
for train_set in ml.SETS:
    for test_set in ml.SETS:
        if train_set != test_set:
            Xtr, ytr, _ = ml.load(train_set)
            Xte, yte, _ = ml.load(test_set)
            
            for seed in range(3):
                result = train_and_test(Xtr, Xte, ytr, yte, ml.robust_map, seed)
                print(f"  {train_set} -> {test_set}, seed {seed}: {result:.4f}")