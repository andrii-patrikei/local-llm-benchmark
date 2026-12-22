import som_lab, inspect
print([n for n in dir(som_lab) if not n.startswith('_')])
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: (round(v,4) if isinstance(v,float) else v) for k,v in ev.items()})