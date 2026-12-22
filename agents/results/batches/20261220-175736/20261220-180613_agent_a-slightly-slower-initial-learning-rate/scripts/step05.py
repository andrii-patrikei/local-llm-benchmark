import som_lab, inspect
src = inspect.getsource(som_lab.initial_weights)
print(src)
src2 = inspect.getsource(som_lab.train_som)
print(src2[:1500])