import movement_lab
import numpy as np

# Test score function with a single seed
result = movement_lab.score(movement_lab.robust_map, seeds=(1,))
print("Single seed result:", result)

# Test with multiple seeds
result = movement_lab.score(movement_lab.robust_map, seeds=(1, 3, 5))
print("Multiple seeds result:", result)