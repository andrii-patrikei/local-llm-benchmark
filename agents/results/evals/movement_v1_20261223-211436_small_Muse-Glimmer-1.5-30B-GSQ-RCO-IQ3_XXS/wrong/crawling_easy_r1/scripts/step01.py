import movement_lab, inspect
print(movement_lab.__file__)
print("SETS", movement_lab.SETS)
for n in ["score","hits","name_groups","robust_map","folds","load"]:
    print("\n===",n)
    print(inspect.getsource(getattr(movement_lab,n)))
print(movement_lab.score(movement_lab.robust_map, seeds=(1,)))
