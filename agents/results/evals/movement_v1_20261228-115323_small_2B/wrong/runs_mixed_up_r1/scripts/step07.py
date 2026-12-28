import movement_lab
import numpy as np

# Check if robust_links is actually being called with seed
Ztr = np.random.rand(54, 27)
Zte = np.random.rand(27, 27)

# Let's manually call robust_links with different seeds to see what happens
for seed in range(5):
    W = movement_lab.train_map(Ztr, seed, size=5, robust=True, passes=1000)
    print(f"Seed {seed}: W.shape = {W.shape}, W.min = {W.min()}")