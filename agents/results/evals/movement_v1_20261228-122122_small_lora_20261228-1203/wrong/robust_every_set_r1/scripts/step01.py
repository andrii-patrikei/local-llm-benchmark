import movement_lab as ml
print(ml.load("rqa"))
print(ml.score(ml.robust_map, seeds=(1,)))
print(ml.score(ml.classical_map, seeds=(1,)))
