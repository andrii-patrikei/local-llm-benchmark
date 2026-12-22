import inspect, som_lab
print([n for n in dir(som_lab) if not n.startswith('_')])
src = inspect.getsource(som_lab)
print(len(src))
print(src[:4000])