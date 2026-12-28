import movement_lab
import numpy as np

# Let's get detailed task distribution for robust_links on autocorr
sets = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
results = {}
for seed in range(5):
    result = movement_lab.score(movement_lab.robust_links, sets=("autocorr",), seeds=(seed,), k=9)
    results[seed] = result
    print(f"Seed {seed}: {result}")

# Now let's check the actual task distribution by looking at what tasks are in the groups
# First, let's manually call robust_links and see what happens
Ztr = np.random.rand(54, 27)
Zte = np.random.rand(27, 27)

# Let's call robust_links and check the tasks
for seed in range(5):
    W = movement_lab.train_map(Ztr, seed, size=5, robust=True, passes=1000)
    lab = movement_lab.read_links(Ztr, W, seed)
    
    # Find the best node
    best_idx = lab[dist(Ztr, W).argmin(1)]
    print(f"Seed {seed}: best node index = {best_idx}")
    
    # The best node should be the one that matches the task
    # Let's check what the task is for this child
    # Actually, we need to look at the data to see what task each child does