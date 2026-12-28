import numpy as np
from som_lab import load_iris, train_som, evaluate, distances, node_species

X, Xz, y = load_iris()
non_setosa_indices = np.where(y != 'setosa')[0]

# Get finished default maps (seed 42)
W, info = train_som(Xz, seed=42)
print(f"Default map W0 shape: {info['W0'].shape}")
print(f"Default map W0 first 5: {info['W0'][:5]}")

# Train default maps on non-setosa flowers with alpha=0.013, sigma=1.0, 2000 steps
Ws, info = train_som(Xz, seed=42, rows=8, cols=5, steps=2000, alpha=(0.013, 0.01),
              sigma=(1.0, 0.5), init="data", init_scale=0.05)

print(f"\nAfter training on non-setosa (2000 steps):")
print(f"Ws shape: {Ws.shape}")
print(f"W0 shape: {info['W0'].shape}")
print(f"W0 first 5: {info['W0'][:5]}")

# Evaluate on 8x5 grid
m = evaluate(Xz, Ws, y, 8, 5)
print(f"\nQE: {round(m['qe'], 4)}, TE: {round(m['te'], 4)}, nodes_used: {m['nodes_used']}, purity: {round(m['purity'], 4)}")

# Get setosa nodes
setosa_nodes = np.argmin(distances(Xz, Ws), axis=1)
print(f"Setosa node count: {len(setosa_nodes)}")

# Count setosa nodes per grid
grid0_8x5 = np.zeros(40)
grid16_10 = np.zeros(160)
for i, node in enumerate(setosa_nodes):
    grid0_8x5[node // 5] += 1
    grid16_10[node // 16] += 1
print(f"Setosa on 8x5: sum={grid0_8x5.sum()}, share={grid0_8x5.sum()/40:.4f}")
print(f"Setosa on 16x10: sum={grid16_10.sum()}, share={grid16_10.sum()/160:.4f}")