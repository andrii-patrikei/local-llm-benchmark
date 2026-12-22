import inspect, som_lab
src = inspect.getsource(som_lab.train_som)
print(src)
print(inspect.getsource(som_lab.schedule))
print(inspect.getsource(som_lab.initial_weights))