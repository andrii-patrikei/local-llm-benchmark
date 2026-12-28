import movement_lab

# Baseline check: movement_lab.score(movement_lab.robust_map, seeds=(1,))
result = movement_lab.score(movement_lab.robust_map, seeds=(1,))
print("Baseline result:", result)