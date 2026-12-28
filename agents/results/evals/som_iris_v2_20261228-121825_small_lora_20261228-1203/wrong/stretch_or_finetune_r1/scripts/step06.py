import inspect, som_lab
print(inspect.signature(som_lab.quantisation_error))
print(inspect.signature(som_lab.topographic_error))
print(inspect.signature(som_lab.purity))
print(inspect.signature(som_lab.distances))
print(inspect.getsource(som_lab.distances))
print(inspect.getsource(som_lab.purity))
print(inspect.getsource(som_lab.topographic_error))
