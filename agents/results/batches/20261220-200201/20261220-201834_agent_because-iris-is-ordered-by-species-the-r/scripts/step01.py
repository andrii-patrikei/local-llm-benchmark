import inspect, som_lab
print(inspect.getsource(som_lab.evaluate))
print(inspect.getsource(som_lab.purity))
print(inspect.getsource(som_lab.topographic_error))
print(inspect.getsource(som_lab.node_species))
print(inspect.getsource(som_lab.train_som)[:1500])