import movement_lab as ml, inspect
print([x for x in dir(ml) if not x.startswith('_')])
print(inspect.signature(ml.score))
print(inspect.signature(ml.train_map))
print(inspect.signature(ml.kmeans))
print(inspect.signature(ml.complete_methods))
print(inspect.getsource(ml.kmeans)[:2000])
print(inspect.getsource(ml.complete_methods))
