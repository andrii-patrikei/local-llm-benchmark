# Baseline check: score with robust_map
from movement_lab import score, load
import os

# Get seed 42 result
result = score(robust_map, seeds=(42,))
print("seed 42 robust_map:", result)