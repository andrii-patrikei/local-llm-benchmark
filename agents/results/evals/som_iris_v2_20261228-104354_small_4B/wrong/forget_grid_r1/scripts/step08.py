from som_lab import *
import numpy as np

def continue_train(W, Xz, y, rows, cols, steps, alpha, sigma, non_setosa_only=True):
    """Continue training a SOM with constant alpha and sigma."""
    n = len(Xz)
    n_nodes = rows * cols
    n_features = Xz.shape[1]
    
    W = W.copy()
    
    if non_setosa_only:
        setosa_mask = y == "setosa"
        sample_idx = np.where(~setosa_mask)[0]  # non-setosa samples
        n_samples = len(sample_idx)
    else:
        sample_idx = np.arange(n)
        n_samples = n
    
    for t in range(steps):
        a, s = schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t % n_samples]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = np.repeat(np.arange(rows), cols) - bmu // cols
        dc = np.tile(np.arange(cols), rows) - bmu % cols
        h = np.exp(-(dr ** 2 + dc ** 2) / (2.0 * s ** 2))
        W += a * h[:, None] * (x - W)
    
    return W

def find_setosa_only_nodes(W, Xz, y, rows, cols):
    """Find nodes that are setosa-only: nodes that win setosa samples and no other species.
    
    Returns a list of node indices that are setosa-only.
    """
    # Get BMU for each sample
    bmu = node_species(Xz, W, y)  # This returns an array of node indices for each sample
    
    # Count how many species each node wins
    n_nodes = rows * cols
    species_counts = np.zeros(n_nodes, dtype=int)
    species_seen = np.zeros(n_nodes, dtype=bool)
    
    for i in range(len(bmu)):
        node = bmu[i]
        species = y[i]
        species_counts[node] += 1
        species_seen[node] = True
    
    # Find setosa-only nodes: nodes that have setosa samples and no other species
    setosa_only_nodes = []
    for node in range(n_nodes):
        if species_counts[node] == 0:
            continue  # Node never wins
        # Check if this node only has setosa samples
        if species_seen[node]:
            # Check if all samples assigned to this node are setosa
            node_samples = np.where(bmu == node)[0]
            if all(y[node_samples] == "setosa"):
                setosa_only_nodes.append(node)
    
    return setosa_only_nodes

# Load data
X, Xz, y = load_iris()

# Train baseline maps
W_8x5, _ = train_som(Xz, rows=8, cols=5, seed=42)
W_16x10, _ = train_som(Xz, rows=16, cols=10, seed=42)

# Continue train for 2000 steps on non-setosa samples
W_8x5_new = continue_train(W_8x5, Xz, y, 8, 5, 2000, (0.013, 0.013), (1.0, 1.0), non_setosa_only=True)
W_16x10_new = continue_train(W_16x10, Xz, y, 16, 10, 2000, (0.013, 0.013), (1.0, 1.0), non_setosa_only=True)

# Find setosa-only nodes
setosa_only_8x5 = find_setosa_only_nodes(W_8x5_new, Xz, y, 8, 5)
setosa_only_16x10 = find_setosa_only_nodes(W_16x10_new, Xz, y, 16, 10)

print("8x5 setosa-only nodes:", setosa_only_8x5)
print("8x5 setosa-only count:", len(setosa_only_8x5))
print("8x5 total nodes:", 8*5)
print("8x5 setosa-only share:", len(setosa_only_8x5) / (8*5))

print("16x10 setosa-only nodes:", setosa_only_16x10)
print("16x10 setosa-only count:", len(setosa_only_16x10))
print("16x10 total nodes:", 16*10)
print("16x10 setosa-only share:", len(setosa_only_16x10) / (16*10))