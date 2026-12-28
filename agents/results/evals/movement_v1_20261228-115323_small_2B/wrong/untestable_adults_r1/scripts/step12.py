import movement_lab
import numpy as np

# First, test the baseline
result = movement_lab.score(movement_lab.robust_map, seeds=(1,))
print("Baseline mean:", result['mean'])

# Now test with multiple seeds
result = movement_lab.score(movement_lab.robust_map, seeds=(1, 3, 5))
print("Multiple seeds mean:", result['mean'])

# Test different methods on the same seeds
seeds = [1, 3, 5]
methods = ['classical_map', 'robust_map', 'robust_links', 'vote_links', 'kmeans_7', 'spectral_7']

print("\nComparing methods on multiple seeds:")
print("=" * 60)

for method in methods:
    result = movement_lab.score(method, seeds=seeds)
    print(f"{method}: {result}")

print("\n" + "=" * 60)
print("Best method (by mean):", max(methods, key=lambda m: movement_lab.score(m, seeds=seeds)['mean']))