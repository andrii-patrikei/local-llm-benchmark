from movement_lab import score, robust_map

# Baseline check: robust_map should give mean between 0.79 and 0.83
result = score(robust_map, seeds=(1,))
print("robust_map baseline result:", result)
print("mean:", result.get("mean", "N/A"))