from movement_lab import score, robust_map, robust_links, classical_map
import numpy as np

# Test classical_map for comparison
classical_map_result = score(classical_map, seeds=(42,))
print("classical_map seed 42:", classical_map_result)
print("Difference from robust_map:", robust_map_result['mean'] - classical_map_result['mean'])