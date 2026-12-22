import inspect, som_lab
src = inspect.getsource(som_lab)
i = src.find("def distances")
print(src[i:i+3000])