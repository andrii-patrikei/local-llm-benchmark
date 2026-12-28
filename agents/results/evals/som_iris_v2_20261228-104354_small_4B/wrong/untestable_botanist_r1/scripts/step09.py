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

def check_wrong_assignment_features(Xz, W, y_num, rows, cols, seed):
    """Check if wrong assignments are 'confused' - i.e., have features between species."""
    assign = np.argmin(distances(Xz, W), axis=1)
    node_species_counts = get_node_majority_species(Xz, W, y_num)
    
    d2 = distances(Xz, W)
    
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
    
    if len(wrong_samples) > 0:
        print(f"  Wrong samples features (Xz):")
        print(f"    Mean: {Xz[wrong_samples].mean(axis=0).astype(float)}")
        print(f"    Std: {Xz[wrong_samples].std(axis=0).astype(float)}")
    
    if len(correct_samples) > 0:
        print(f"  Correct samples features (Xz):")
        print(f"    Mean: {Xz[correct_samples].mean(axis=0).astype(float)}")
        print(f"    Std: {Xz[correct_samples].std(axis=0).astype(float)}")

# Test with 5 seeds
print("Checking wrong assignment features (5 seeds):")
for seed in [42, 100, 200, 300, 400]:
    W, _ = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=seed)
    check_wrong_assignment_features(Xz, W, y_num, 8, 5, seed)