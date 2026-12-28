import som_lab, inspect
print("evaluate" in dir(som_lab))
print(inspect.signature(som_lab.evaluate))
print(inspect.signature(som_lab.evaluate_many))
print([x for x in dir(som_lab) if not x.startswith('_')])
