import som_lab, inspect, types
print("som_lab type", type(som_lab))
print("som_lab.__file__" if hasattr(som_lab,'__file__') else "no file")
print("som_lab.__dict__" if hasattr(som_lab,'__dict__') else "no __dict__")
print([x for x in dir(som_lab) if not x.startswith('_')])
print("evaluate" in dir(som_lab))
print(inspect.getsource(som_lab.evaluate)[:1000])
