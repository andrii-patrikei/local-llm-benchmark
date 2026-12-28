import movement_lab
import numpy as np

# Run robust_links on autocorr set with 5 seeds
sets = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
results = {}
for seed in range(5):
    result = movement_lab.score(movement_lab.robust_links, sets=("autocorr",), seeds=(seed,), k=9)
    results[seed] = result
print(f"Results for 5 seeds: {results}")

# Now let's check the actual task distribution
print("\n\nDetailed task analysis:")
for seed in range(5):
    result = movement_lab.score(movement_lab.robust_links, sets=("autocorr",), seeds=(seed,), k=9)
    print(f"Seed {seed}: {result}")