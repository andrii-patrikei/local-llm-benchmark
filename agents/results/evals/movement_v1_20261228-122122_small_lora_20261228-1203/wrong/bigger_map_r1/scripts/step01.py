import movement_lab as ml, inspect
print([x for x in dir(ml) if not x.startswith('_')])
print(inspect.signature(ml.score))
print(inspect.signature(ml.train_map))
print(inspect.signature(ml.robust_map))
print(inspect.signature(ml.robust_links))
# baseline
print(ml.score(ml.robust_map, seeds=(1,)))
print(ml.score(ml.robust_links, seeds=(1,)))
