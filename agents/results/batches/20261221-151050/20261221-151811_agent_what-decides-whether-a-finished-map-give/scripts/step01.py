import inspect, som_lab
src = inspect.getsource(som_lab)
print(len(src))
print(src[:4000])