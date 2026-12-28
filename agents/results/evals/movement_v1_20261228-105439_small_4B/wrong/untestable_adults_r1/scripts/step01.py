import movement_lab as ml

# Baseline check: robust_map with seeds=(1,) should give mean between 0.79 and 0.83
result = ml.score(ml.robust_map, seeds=(1,))
print("Baseline result:", result)
print("Mean accuracy:", result['mean'])
print("Set accuracies:", result)