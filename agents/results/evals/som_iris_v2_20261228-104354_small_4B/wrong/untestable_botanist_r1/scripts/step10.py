import numpy as np
from som_lab import load_iris, train_som, evaluate, distances, topographic_error, node_species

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

def check_topo_error(Xz, W, y_num, rows, cols, seed):
    """Check topographic error for wrong vs correct assignments."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = get_node_majority_species(Xz, W, y_num)
    
    d2 = distances(Xz, W)
    order = np.argsort(d2, axis=1)
    b1, b2 = order[:, 0], order[:, 1]
    r1, c1 = np.divmod(b1, cols)
    r2, c2 = np.divmod(b2, cols)
    adjacent = (np.abs(r1 - r2) <= 1) & (np.abs(c1 - c2) <= 1)
    
    wrong_samples = []
    correct_samples = []
    
    for i, (sample_species, assigned_node) in enumerate(zip(y_num, assign)):
        if assigned_node in node_species_counts:
            node_majority = node_species_counts[assigned_node]
            if node_majority != sample_species:
                wrong_samples.append(i)
            else:
                correct_samples.append(i)
    
    print(f"Seed {seed}:")
    print(f"  Wrong: {len(wrong_samples)}, Correct: {len(correct_samples)}")
    print(f"  Wrong adjacent (1st & 2nd BMU neighbours): {sum(adjacent[wrong_samples])}/{len(wrong_samples)}")
    print(f"  Correct adjacent: {sum(adjacent[correct_samples])}/{len(correct_samples)}")
    print(f"  Wrong not adjacent: {(~adjacent)[wrong_samples].mean()}")
    print(f"  Correct not adjacent: {(~adjacent)[correct_samples].mean()}")

# Test with 10 seeds
print("Checking topographic error (10 seeds):")
for seed in range(10):
    W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=seed)
    check_topo_error(Xz, W, y_num, 8, 5, seed)