import inspect, som_lab
src = inspect.getsource(som_lab.schedule)
print(src)
src2 = inspect.getsource(som_lab.train_som)
print(src2[:2500])