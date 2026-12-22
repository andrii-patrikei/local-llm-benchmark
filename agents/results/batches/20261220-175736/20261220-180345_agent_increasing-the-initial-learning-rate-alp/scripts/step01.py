import som_lab, inspect, numpy as np
print(inspect.signature(som_lab.train_som))
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
r = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: round(v,4) for k,v in r.items()})
print("train_som defaults alpha/sigma:", inspect.signature(som_lab.train_som).parameters['alpha'].default,
      inspect.signature(som_lab.train_som).parameters['sigma'].default)