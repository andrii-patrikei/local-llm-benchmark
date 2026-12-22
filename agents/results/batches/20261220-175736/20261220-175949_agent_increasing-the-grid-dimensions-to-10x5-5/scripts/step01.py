import som_lab, numpy as np, inspect
print(inspect.getsource(som_lab.evaluate))
print(inspect.getsource(som_lab.quantisation_error))
print(inspect.getsource(som_lab.topographic_error))
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print(res)