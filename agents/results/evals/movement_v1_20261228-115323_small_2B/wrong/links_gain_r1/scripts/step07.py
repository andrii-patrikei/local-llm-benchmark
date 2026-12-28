from movement_lab import score, robust_map, robust_links, classical_map

rob_map_result = score(robust_map, seeds=(42,))
classical_map_result = score(classical_map, seeds=(42,))
print("robust_map seed 42:", rob_map_result)
print("classical_map seed 42:", classical_map_result)
print("Difference:", rob_map_result['mean'] - classical_map_result['mean'])