import movement_lab
import numpy as np

# Test different methods on multiple seeds
seeds = [1, 3, 5]
methods = ['classical_map', 'robust_map', 'robust_links', 'vote_links', 'kmeans_7', 'spectral_7']

print("Comparing methods on multiple seeds:")
print("=" * 60)

for method in methods:
    result = movement_lab.score(method, seeds=seeds)
    print(f"{method}: {result}")

print("\n" + "=" * 60)
print("Best method (by mean):", max(methods, key=lambda m: movement_lab.score(m, seeds=seeds)['mean']))