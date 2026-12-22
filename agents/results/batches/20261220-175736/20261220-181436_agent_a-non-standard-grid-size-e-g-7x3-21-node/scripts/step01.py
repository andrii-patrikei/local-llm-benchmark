import numpy as np, inspect, som_lab
print([n for n in dir(som_lab) if not n.startswith('_')])
# baseline check
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", ev)
