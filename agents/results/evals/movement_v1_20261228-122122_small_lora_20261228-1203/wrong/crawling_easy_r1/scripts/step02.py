import movement_lab as ml
print("baseline", ml.score(ml.robust_map, seeds=(1,)))
print("shapes", [len(ml.folds(ml.load("spectr"))[2], 1))
