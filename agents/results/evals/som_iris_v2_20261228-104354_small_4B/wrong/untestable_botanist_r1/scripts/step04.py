import numpy as np
from som_lab import load_iris, train_som, evaluate, distances, node_species, purity

# Load data
X, Xz, y = load_iris()

# Convert y to numeric for easier handling
species_map = {"setosa": 0, "versicolor": 1, "virginica": 2}
y_num = np.array([species_map[s] for s in y])
y_str = y  # keep original strings for reference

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

def test_hypothesis(Xz, W, y_num, rows, cols, seed):
    """Test hypothesis for one seed: compare QE of wrong vs correct assignments."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = get_node_majority_species(Xz, W, y_num)
    
    # For each sample, is it assigned to the wrong species node?
    wrong_assign = []
    correct_assign = []
    wrong_qe = []
    correct_qe = []
    
    for i, assigned_node in enumerate(assign):
        if assigned_node in node_species_counts:
            node_majority = node_species_counts[assigned_node]
            if node_majority != y_num[i]:
                wrong_assign.append(i)
                wrong_qe.append(distances(Xz, W)[i])
            else:
                correct_assign.append(i)
                correct_qe.append(distances(Xz, W)[i])
    
    if len(wrong_qe) == 0:
        return None, None, None
    
    wrong_mean_qe = np.mean(wrong_qe)
    correct_mean_qe = np.mean(correct_qe)
    
    print(f"Seed {seed}:")
    print(f"  Wrong assignments: {len(wrong_assign)}, Correct assignments: {len(correct_assign)}")
    print(f"  Wrong mean QE: {wrong_mean_qe:.4f}")
    print(f"  Correct mean QE: {correct_mean_qe:.4f}")
    print(f"  Wrong > Correct: {wrong_mean_qe > correct_mean_qe}")
    
    return wrong_mean_qe, correct_mean_qe, len(wrong_assign)

# Test with 20 seeds
print("Testing hypothesis with 20 seeds:")
results = []
for seed in range(20):
    W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=seed)
    wrong_qe, correct_qe, count = test_hypothesis(Xz, W, y_num, 8, 5, seed)
    if wrong_qe is not None:
        results.append({
            'seed': seed,
            'wrong_qe': wrong_qe,
            'correct_qe': correct_qe,
            'count': count
        })

# Summary
print("\nSummary (20 seeds):")
wrong_means = [r['wrong_qe'] for r in results]
correct_means = [r['correct_qe'] for r in results]
print(f"Mean wrong QE: {np.mean(wrong_means):.4f} ± {np.std(wrong_means):.4f}")
print(f"Mean correct QE: {np.mean(correct_means):.4f} ± {np.std(correct_means):.4f}")
print(f"Wrong > Correct in {sum(1 for r in results if r['wrong_qe'] > r['correct_qe'])}/20 seeds")