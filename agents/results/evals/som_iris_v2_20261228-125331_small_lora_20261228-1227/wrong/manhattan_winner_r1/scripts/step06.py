import som_lab, inspect
print([x for x in dir(som_lab) if not x.startswith('_')])
print(inspect.getsource(som_lab.train_som))
