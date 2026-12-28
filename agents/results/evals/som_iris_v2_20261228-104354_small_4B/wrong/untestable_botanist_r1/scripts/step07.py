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

def analyze_wrong_assignments(Xz, W, y_num, rows, cols, seed):
    """Analyze wrong assignments in detail."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = get_node_majority_species(Xz, W, y_num)
    
    d2 = distances(Xz, W)
    
    wrong_by_species = {0: [], 1: [], 2: []}  # wrong species -> list of samples
    correct_by_species = {0: [], 1: [], 2: []}
    
    for i, (sample_species, assigned_node) in enumerate(zip(y_num, assign)):
        if assigned_node in node_species_counts:
            node_majority = node_species_counts[assigned_node]
            if node_majority != sample_species:
                wrong_by_species[sample_species].append(i)
            else:
                correct_by_species[sample_species].append(i)
    
    print(f"Seed {seed}:")
    for species in [0, 1, 2]:
        wrong = wrong_by_species[species]
        correct = correct_by_species[species]
        if len(wrong) > 0:
            print(f"  Species {species} (wrong): {len(wrong)} samples, mean d2={np.mean(d2[wrong]):.4f}")
        if len(correct) > 0:
            print(f"  Species {species} (correct): {len(correct)} samples, mean d2={np.mean(d2[correct]):.4f}")

# Test with seed 42 (baseline)
print("Baseline seed 42:")
W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=42)
analyze_wrong_assignments(Xz, W, y_num, 8, 5, 42)

# Test with another seed
print("\nSeed 100:")
W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=100)
analyze_wrong_assignments(Xz, W, y_num, 8, 5, 100)