import inspect, som_lab
src = inspect.getsource(som_lab)
print(src[4000:])