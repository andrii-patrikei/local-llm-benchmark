import inspect, som_lab
src = inspect.getsource(som_lab.train_som)
print(src[src.find('bmus = np.empty'):])
print("---schedule---")
print(inspect.getsource(som_lab.schedule))