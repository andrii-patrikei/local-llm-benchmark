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

def check_wrong_assignment_confusion(Xz, W, y_num, rows, cols, seed):
    """Check if wrong assignments have features that suggest confusion."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = get_node_majority_species(Xz, W, y_num)
    
    d2 = distances(Xz, W)
    
    # For wrong assignments, check if they're close to nodes of other species
    wrong_samples = []
    for i, (sample_species, assigned_node) in enumerate(zip(y_num, assign)):
        if assigned_node in node_species_counts:
            node_majority = node_species_counts[assigned_node]
            if node_majority != sample_species:
                wrong_samples.append(i)
    
    if len(wrong_samples) == 0:
        print(f"Seed {seed}: No wrong assignments")
        return
    
    print(f"Seed {seed}:")
    print(f"  Wrong samples: {len(wrong_samples)}")
    
    # Check distances to nodes of other species
    d2_all = distances(Xz, W)
    for i in wrong_samples:
        sample_species = y_num[i]
        assigned_node = assign[i]
        node_majority = node_species_counts[assigned_node]
        
        # Find nodes of other species
        for node in np.unique(assign):
            if node != assigned_node and node in node_species_counts:
                node_majority_other = node_species_counts[node]
                if node_majority_other != sample_species:
                    # Sample is close to a node of a different species
                    dist = d2_all[i, node]
                    print(f"    Sample {i} (species {sample_species}) assigned to node {assigned_node} (majority {node_majority}), "
                          f"but close to node {node} (majority {node_majority_other}): d2={dist:.4f}")

# Test with 5 seeds
print("Checking wrong assignment confusion (5 seeds):")
for seed in range(5):
    W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=seed)
    check_wrong_assignment_confusion(Xz, W, y_num, 8, 5, seed)