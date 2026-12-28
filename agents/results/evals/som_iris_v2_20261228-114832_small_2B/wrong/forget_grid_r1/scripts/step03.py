import numpy as np
from som_lab import load_iris, train_som, evaluate, node_species
X, Xz, y = load_iris()
# Get indices of non-setosa samples (not 'setosa')
non_setosa_mask = y != 'setosa'
non_setosa_indices = np.where(non_setosa_mask)[0]
print(f"Number of non-setosa samples: {len(non_setosa_indices)}")
print(f"Indices: {non_setosa_indices[:10]}...")