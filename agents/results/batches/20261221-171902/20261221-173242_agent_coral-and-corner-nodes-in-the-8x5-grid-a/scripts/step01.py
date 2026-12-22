import som_lab, inspect, numpy as np
print(inspect.getsource(som_lab.evaluate))
print(inspect.getsource(som_lab.node_species))
print(inspect.getsource(som_lab.quantisation_error))
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", ev)