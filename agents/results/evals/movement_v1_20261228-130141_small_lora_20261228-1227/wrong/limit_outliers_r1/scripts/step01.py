import movement_lab as ml, numpy as np
print("SETS", ml.SETS)
print("baseline robust_map", ml.score(ml.robust_map, seeds=range(3)))
print("baseline classical_map", ml.score(ml.classical_map, seeds=range(3)))
