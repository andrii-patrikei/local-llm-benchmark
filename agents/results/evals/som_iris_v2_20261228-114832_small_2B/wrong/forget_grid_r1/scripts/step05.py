import numpy as np
from som_lab import load_iris, train_som, evaluate, node_species

X, Xz, y = load_iris()
non_setosa_indices = np.where(y != 'setosa')[0]
print(f"Number of non-setosa samples: {len(non_setosa_indices)}")

# Train on non-setosa flowers with default settings
Ws, info = train_som(Xz, seed=42, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01),
              sigma=(3.0, 0.5), init="data", init_scale=0.05)
print(f"Maps shape: {Ws.shape}")

# Evaluate on 8x5 grid
m = evaluate(Xz, Ws, y, 8, 5)
print(f"QE: {round(m['qe'], 4)}, TE: {round(m['te'], 4)}, nodes_used: {m['nodes_used']}, purity: {round(m['purity'], 4)}")