import movement_lab as ml
import numpy as np

def train_and_test(Xtr, Xte, ytr, yte, method, seed):
    """Train on Xtr, test on Xte using method."""
    groups_tr, groups_te = method(Xtr, Xte, seed)
    
    def name_groups(groups, y):
        T = np.zeros((int(max(groups)) + 1, 8), int)
        np.add.at(T, (groups, y), 1)
        return T[:, 1:].argmax(1) + 1
    
    def hits(gtr, gte, ytr, yte):
        gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
        name = np.append(name_groups(gtr, ytr), np.zeros(7, int))
        return name[np.minimum(gte, len(name) - 1)] == yte
    
    return float(np.mean(hits))

# Test cross-age generalization: vy children -> non-vy children
print("Testing vy children -> non-vy children:")
vy_names = np.array(['vy10', 'vy12', 'vy14', 'vy15', 'vy19', 'vy20', 'vy21'])
vy_children = np.array([c in vy_names for c in ml.load("rqa")[2]])
non_vy_children = ~vy_children

vy_indices = np.where(vy_children)[0]
non_vy_indices = np.where(non_vy_children)[0]

X_vy, y_vy, _ = ml.load("rqa")[vy_indices]
y_vy = y_vy[vy_indices]
X_nv, y_nv, _ = ml.load("rqa")[non_vy_indices]
y_nv = y_nv[non_vy_indices]

print(f"vy children: {len(vy_indices)}, non-vy: {len(non_vy_indices)}")

for seed in range(5):
    result = train_and_test(X_vy, X_nv, y_vy, y_nv, ml.robust_map, seed)
    print(f"  vy -> nv, seed {seed}: {result:.4f}")