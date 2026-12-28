from som_lab import load_iris, train_many
import numpy as np

X, Xz, y = load_iris()

# Train with 50 seeds
Ws = train_many(Xz, seeds=range(50))

# Check unique shapes
unique_shapes = set(Ws.shape)
print("Unique shapes:", sorted(unique_shapes))

# Check what seeds have valid 40,4 shape
valid_seeds = [s for s in range(50) if Ws[s].shape == (40, 4)]
print("Seeds with valid (40,4) shape:", valid_seeds)