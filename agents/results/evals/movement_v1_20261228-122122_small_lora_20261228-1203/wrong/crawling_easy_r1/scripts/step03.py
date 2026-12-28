import movement_lab as ml
print("baseline", ml.score(ml.robust_map, seeds=(1,)))
print("folds 1", len(ml.folds(ml.load("spectr"))[2], 1))
