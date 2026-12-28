import movement_lab
import numpy as np

# Let's trace through what's happening
Ztr = np.random.rand(54, 27)
Zte = np.random.rand(27, 27)

# Test robust_links with different seeds
for seed in range(5):
    W_seed0 = movement_lab.train_map(Ztr, seed, size=5, robust=True, passes=1000)
    W_seed1 = movement_lab.train_map(Ztr, seed+1, size=5, robust=True, passes=1000)
    print(f"Seed {seed}: W0.min={W_seed0.min().min():.6f}, W1.min={W_seed1.min().min():.6f}")
    print(f"  Are they equal? {np.allclose(W_seed0, W_seed1)}")
    print()