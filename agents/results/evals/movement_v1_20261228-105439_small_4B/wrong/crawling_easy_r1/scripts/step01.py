import movement_lab
# Baseline check: robust_map with seeds=(1,)
result = movement_lab.score(movement_lab.robust_map, seeds=(1,))
print("Baseline robust_map result:", result)