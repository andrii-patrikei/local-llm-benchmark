import movement_lab
import numpy as np

# Test train_map with different seeds to see if seed works
Z = np.random.rand(5, 27)  # small sample
for seed in range(3):
    W_seed0 = movement_lab.train_map(Z, seed, size=5, robust=True, passes=1000)
    W_seed1 = movement_lab.train_map(Z, seed+1, size=5, robust=True, passes=1000)
    print(f"Seed {seed}: min={W_seed0.min()}, max={W_seed0.max()}")
    print(f"Seed {seed+1}: min={W_seed1.min()}, max={W_seed1.max()}")
    print(f"Are they equal? {np.allclose(W_seed0, W_seed1)}")
    print()