from movement_lab import score, load, robust_map
import os

# Get seed 42 result
result = score(robust_map, seeds=(42,))
print("seed 42 robust_map:", result)