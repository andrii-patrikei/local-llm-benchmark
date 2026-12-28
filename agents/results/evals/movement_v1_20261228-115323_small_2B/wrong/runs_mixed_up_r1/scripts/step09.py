import movement_lab
import numpy as np

# Check the score function call flow
Ztr = np.random.rand(54, 27)
Zte = np.random.rand(27, 27)

# Let's manually call robust_links with different seeds to see what happens
for seed in range(5):
    W = movement_lab.train_map(Ztr, seed, size=5, robust=True, passes=1000)
    
    # Now call robust_links
    lab = movement_lab.read_links(Ztr, W, seed)
    print(f"Seed {seed}: lab.min = {lab.min()}, lab.max = {lab.max()}")
    print(f"  lab[0] = {lab[0]}")
    
    # Now call score with robust_links
    result = movement_lab.score(movement_lab.robust_links, sets=("autocorr",), seeds=(seed,), k=9)
    print(f"Score result: {result}")
    print()