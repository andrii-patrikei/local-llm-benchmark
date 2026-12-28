from som_lab import load_iris, train_som, evaluate
import numpy as np

# Load data
X, Xz, y = load_iris()

# Train baseline maps for 8x5 and 16x10 grids (seed 42)
W_8x5, info_8x5 = train_som(Xz, rows=8, cols=5, seed=42)
W_16x10, info_16x10 = train_som(Xz, rows=16, cols=10, seed=42)

# Evaluate both
m_8x5 = evaluate(Xz, W_8x5, y, 8, 5)
m_16x10 = evaluate(Xz, W_16x10, y, 16, 10)

print("8x5 baseline:", {k: round(v, 4) if isinstance(v, float) else v for k, v in m_8x5.items()})
print("16x10 baseline:", {k: round(v, 4) if isinstance(v, float) else v for k, v in m_16x10.items()})
print("Expected 8x5: qe=0.3706, te=0.0267")