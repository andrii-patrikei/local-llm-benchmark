import som_lab, inspect
print(inspect.getsource(som_lab.train_som)[:2000])
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
print("info", info)
print(som_lab.evaluate(Xz, W, y, 8, 5))
