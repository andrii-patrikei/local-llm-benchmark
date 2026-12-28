import movement_lab as ml, inspect
print([x for x in dir(ml) if not x.startswith('_')])
print(inspect.getsource(ml.score)[:2000])
print(inspect.getsource(ml.train_map)[:2000])
X,y,child=ml.load('rqa'); print(X.shape, y[:5])
print(ml.score(ml.robust_map, seeds=range(3)))
print(ml.score(ml.robust_map, seeds=(1,)))  # baseline check
