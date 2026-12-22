import inspect, som_lab
print(inspect.getsource(som_lab.initial_weights))
print(inspect.getsource(som_lab.evaluate))
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
print(som_lab.evaluate(Xz, W, y, 8, 5))