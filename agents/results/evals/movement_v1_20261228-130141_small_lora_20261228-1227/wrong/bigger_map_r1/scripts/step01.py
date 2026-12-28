import movement_lab as ml
print("SETS", ml.SETS)
print("baseline robust_map", ml.score(ml.robust_map, seeds=(1,)))
# check robust_links signature
import inspect
print(inspect.signature(ml.robust_links))
print(inspect.signature(ml.train_map))
