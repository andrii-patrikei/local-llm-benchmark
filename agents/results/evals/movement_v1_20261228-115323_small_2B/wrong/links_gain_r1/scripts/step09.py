from movement_lab import score, robust_map, robust_links, classical_map

# Test classical_map vs robust_map
classical_result = score(classical_map, seeds=(42,))
rob_map_result = score(robust_map, seeds=(42,))
rob_links_result = score(robust_links, seeds=(42,))

print("classical_map mean:", classical_result['mean'])
print("robust_map mean:", rob_map_result['mean'])
print("robust_links mean:", rob_links_result['mean'])

print("\nclassical_map - robust_map:", classical_result['mean'] - rob_map_result['mean'])
print("robust_map - robust_links:", rob_map_result['mean'] - rob_links_result['mean'])
print("robust_links - classical_map:", rob_links_result['mean'] - classical_result['mean'])