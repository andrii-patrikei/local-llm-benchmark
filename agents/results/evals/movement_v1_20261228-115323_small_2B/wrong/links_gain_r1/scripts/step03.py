from movement_lab import score, robust_map, robust_links
import numpy as np

# Test both methods on seed 42
robust_map_result = score(robust_map, seeds=(42,))
robust_links_result = score(robust_links, seeds=(42,))

print("robust_map seed 42:", robust_map_result)
print("robust_links seed 42:", robust_links_result)
print("Difference:", robust_map_result['mean'] - robust_links_result['mean'])