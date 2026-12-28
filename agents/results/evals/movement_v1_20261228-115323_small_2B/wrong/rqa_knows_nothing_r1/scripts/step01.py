import movement_lab
print("Baseline: robust_map with seed 1")
result = movement_lab.score(movement_lab.robust_map, seeds=(1,))
print(result)