from som_lab import load_iris, train_som, evaluate, distances, node_species, topographic_error
import numpy as np
from collections import Counter

# Load data
X, Xz, y = load_iris()
rows, cols = 8, 5
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, rows, cols)

# Get sample indices for each node
d2 = distances(Xz, W)
assign = np.argmin(d2, axis=1)

# For each node, check if it's a "wrong species" node
# A wrong species node is one where the majority species != the correct species
# Correct species = the species of the samples in that node (the true species)
# Majority species = the most common species among samples in that node

wrong_species_nodes = []
for node in np.unique(assign):
    samples = np.where(assign == node)[0]
    if len(samples) > 0:
        correct_species = y[samples]
        majority = Counter(y[samples]).most_common(1)[0][0]
        # Wrong if correct species is different from majority
        if correct_species[0] != majority:
            wrong_species_nodes.append((node, correct_species[0], majority))

print(f"Number of wrong species nodes: {len(wrong_species_nodes)}")
for node, correct, majority in wrong_species_nodes:
    print(f"Node {node}: correct={correct}, majority={majority}")

# Now check if wrong species nodes have high topographic error
# Topographic error measures how often 1st and 2nd BMU are not neighbors
te = topographic_error(d2, cols)
print(f"\nTopographic error: {te}")

# Check what species are grouped with wrong species nodes
for node, correct, majority in wrong_species_nodes:
    samples = np.where(assign == node)[0]
    species_in_node = y[samples]
    print(f"Node {node}: species_in_node={species_in_node}")