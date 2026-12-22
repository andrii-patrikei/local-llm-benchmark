import inspect, som_lab
src = inspect.getsource(som_lab.train_som)
print(src)
src2 = inspect.getsource(som_lab.initial_weights)
print(src2)
print(inspect.getsource(som_lab.schedule))