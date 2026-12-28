from som_lab import load_iris, train_many
import numpy as np

X, Xz, y = load_iris()

# Train with 50 seeds
Ws = train_many(Xz, seeds=range(50))

# Check shape for each seed
for i in range(50):
    print(f"Seed {i}: shape={Ws[i].shape}")