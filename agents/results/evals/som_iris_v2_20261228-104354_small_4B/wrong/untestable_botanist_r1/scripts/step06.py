import numpy as np
from som_lab import load_iris, train_som, evaluate, distances

# Load data
X, Xz, y = load_iris()
species_map = {"setosa": 0, "versicolor": 1, "virginica": 2}
y_num = np.array([species_map[s] for s in y])

def get_node_species_distribution(Xz, W, y_num):
    """For each node, return the species distribution."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = {}
    for node in np.unique(assign):
        nodes_samples = assign == node
        node_species = y_num[nodes_samples]
        counts = np.bincount(node_species, minlength=3)
        node_species_counts[node] = tuple(counts)
    return node_species_counts

def check_node_purity(Xz, W, y_num, rows, cols, seed):
    """For each node, check if it's pure or mixed."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = get_node_species_distribution(Xz, W, y_num)
    
    mixed_nodes = []
    pure_nodes = []
    mixed_samples = []
    pure_samples = []
    
    for i, assigned_node in enumerate(assign):
        if assigned_node in node_species_counts:
            counts = node_species_counts[assigned_node]
            max_species = np.argmax(counts)
            if counts[max_species] == len(counts):
                # Pure node
                pure_nodes.append(assigned_node)
                pure_samples.append(i)
            else:
                # Mixed node
                mixed_nodes.append(assigned_node)
                mixed_samples.append(i)
    
    print(f"Seed {seed}:")
    print(f"  Pure nodes: {len(pure_nodes)}, Mixed nodes: {len(mixed_nodes)}")
    print(f"  Pure samples: {len(pure_samples)}, Mixed samples: {len(mixed_samples)}")
    
    if len(mixed_samples) > 0:
        d2 = distances(Xz, W)
        mixed_d2 = d2[mixed_samples]
        print(f"  Mixed samples mean d2: {np.mean(mixed_d2):.4f}")
    
    if len(pure_samples) > 0:
        d2 = distances(Xz, W)
        pure_d2 = d2[pure_samples]
        print(f"  Pure samples mean d2: {np.mean(pure_d2):.4f}")
    
    return mixed_samples, pure_samples

# Test with 10 seeds
print("Testing node purity with 10 seeds:")
for seed in range(10):
    W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=seed)
    mixed, pure = check_node_purity(Xz, W, y_num, 8, 5, seed)