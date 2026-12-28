import movement_lab as ml
print("baseline", ml.score(ml.robust_map, seeds=(1,)))
print("folds 1", len(ml.folds(ml.load("spectr"))[2], 1))
print("folds 0", len(ml.folds(ml.load("spectr"))[0], 1))
print("folds 2", len(ml.folds(ml.load("spectr"))[2], 1))
