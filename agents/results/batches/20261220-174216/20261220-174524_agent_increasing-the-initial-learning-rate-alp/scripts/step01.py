import som_lab, inspect
src = inspect.getsource(som_lab)
print(len(src.splitlines()), "lines")
print(src[:3000])