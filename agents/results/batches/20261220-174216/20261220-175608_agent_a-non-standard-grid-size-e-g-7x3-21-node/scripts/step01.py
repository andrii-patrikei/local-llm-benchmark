import inspect, som_lab
print(inspect.getsource(som_lab.train_som)[:1500])
print('---')
print(inspect.getsource(som_lab.evaluate))