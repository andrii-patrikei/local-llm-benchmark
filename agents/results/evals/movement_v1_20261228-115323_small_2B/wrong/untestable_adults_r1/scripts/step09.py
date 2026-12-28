import movement_lab
import numpy as np

# Test with different seeds
for seed in [1, 2, 3, 5, 10]:
    result = movement_lab.score(movement_lab.robust_map, seeds=(seed,))
    print(f"seed {seed}: mean={result['mean']:.4f}")