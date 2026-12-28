from som_lab import load_iris, train_som
import numpy as np

X, Xz, y = load_iris()

# Check which seeds are failing
failing_seeds = [1, 5, 9, 10, 11, 12, 22, 31, 36, 44, 45, 48]

for seed in failing_seeds:
    try:
        W, info = train_som(Xz, seed=seed)
        print(f"Seed {seed}: TRAINED, shape={W.shape}")
    except Exception as e:
        print(f"Seed {seed}: FAILED - {e}")