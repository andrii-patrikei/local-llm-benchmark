import movement_lab
import numpy as np

# Baseline check
result = movement_lab.score(movement_lab.robust_map, seeds=(1,))
print("Baseline mean:", result['mean'])

# Now test different methods on the same seeds to compare their performance
methods = ['classical_map', 'robust_map', 'robust_links', 'vote_links', 'kmeans_7', 'spectral_7']
seeds = [1, 3, 5]  # 5 seeds as mentioned in hypothesis

for method in methods:
    result = movement_lab.score(method, seeds=seeds)
    print(f"{method} mean:", result['mean'])