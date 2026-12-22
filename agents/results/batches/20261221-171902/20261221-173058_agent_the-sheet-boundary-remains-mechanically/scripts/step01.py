import som_lab, inspect
src = inspect.getsource(som_lab)
print(len(src))
print(src[:4000])