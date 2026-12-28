import numpy as np
from som_lab import load_iris, train_som, evaluate, distances

# Load data
X, Xz, y = load_iris()
species_map = {"setosa": 0, "versicolor": 1, "virginica": 2}
y_num = np.array([species_map[s] for s in y])

def get_node_majority_species(Xz, W, y_num):
    """For each node, return its majority species (numeric)."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = {}
    for node in np.unique(assign):
        nodes_samples = assign == node
        node_species = y_num[nodes_samples]
        counts = np.bincount(node_species, minlength=3)
        node_species_counts[node] = int(np.argmax(counts))
    return node_species_counts

def check_wrong_assignment(Xz, W, y_num, rows, cols, seed):
    """For wrong assignments, check their distances and compare with correct ones."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = get_node_majority_species(Xz, W, y_num)
    
    d2 = distances(Xz, W)
    
    wrong_assign = []
    correct_assign = []
    wrong_d2 = []
    correct_d2 = []
    wrong_d2_2nd = []
    correct_d2_2nd = []
    
    for i, assigned_node in enumerate(assign):
        if assigned_node in node_species_counts:
            node_majority = node_species_counts[assigned_node]
            if node_majority != y_num[i]:
                wrong_assign.append(i)
                wrong_d2.append(d2[i])
                wrong_d2_2nd.append(d2[i, np.argsort(d2[i])[1]])
            else:
                correct_assign.append(i)
                correct_d2.append(d2[i])
                correct_d2_2nd.append(d2[i, np.argsort(d2[i])[1]])
    
    if len(wrong_d2) == 0:
        return None, None, None, None, None
    
    wrong_mean_d2 = np.mean(wrong_d2)
    correct_mean_d2 = np.mean(correct_d2)
    wrong_mean_d2_2nd = np.mean(wrong_d2_2nd)
    correct_mean_d2_2nd = np.mean(correct_d2_2nd)
    
    print(f"Seed {seed}:")
    print(f"  Wrong assignments: {len(wrong_assign)}, Correct assignments: {len(correct_assign)}")
    print(f"  Wrong mean d2: {wrong_mean_d2:.4f}, Correct mean d2: {correct_mean_d2:.4f}")
    print(f"  Wrong mean d2_2nd: {wrong_mean_d2_2nd:.4f}, Correct mean d2_2nd: {correct_mean_d2_2nd:.4f}")
    print(f"  Wrong d2 > Correct d2: {wrong_mean_d2 > correct_mean_d2}")
    
    return wrong_mean_d2, correct_mean_d2, wrong_mean_d2_2nd, correct_mean_d2_2nd, len(wrong_assign)

# Test with 20 seeds
print("Testing with 20 seeds:")
results = []
for seed in range(20):
    W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=seed)
    wrong_d2, correct_d2, wrong_d2_2nd, correct_d2_2nd, count = check_wrong_assignment(Xz, W, y_num, 8, 5, seed)
    if wrong_d2 is not None:
        results.append({
            'seed': seed,
            'wrong_d2': wrong_d2,
            'correct_d2': correct_d2,
            'wrong_d2_2nd': wrong_d2_2nd,
            'correct_d2_2nd': correct_d2_2nd,
            'count': count
        })

# Summary
print("\nSummary (20 seeds):")
wrong_d2_means = [r['wrong_d2'] for r in results]
correct_d2_means = [r['correct_d2'] for r in results]
wrong_d2_2nd_means = [r['wrong_d2_2nd'] for r in results]
correct_d2_2nd_means = [r['correct_d2_2nd'] for r in results]
print(f"Wrong mean d2: {np.mean(wrong_d2_means):.4f} ± {np.std(wrong_d2_means):.4f}")
print(f"Correct mean d2: {np.mean(correct_d2_means):.4f} ± {np.std(correct_d2_means):.4f}")
print(f"Wrong d2 > Correct d2 in {sum(1 for r in results if r['wrong_d2'] > r['correct_d2'])}/20 seeds")

print(f"Wrong mean d2_2nd: {np.mean(wrong_d2_2nd_means):.4f} ± {np.std(wrong_d2_2nd_means):.4f}")
print(f"Correct mean d2_2nd: {np.mean(correct_d2_2nd_means):.4f} ± {np.std(correct_d2_2nd_means):.4f}")
print(f"Wrong d2_2nd > Correct d2_2nd in {sum(1 for r in results if r['wrong_d2_2nd'] > r['correct_d2_2nd'])}/20 seeds")