import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: (round(v,4) if isinstance(v,float) else v) for k,v in res.items()})
print(som_lab.schedule(0,10000,(0.5,0.01)), som_lab.schedule(9999,10000,(0.5,0.01)))
print(som_lab.schedule(0,10000,(0.5,0.1)), som_lab.schedule(9999,10000,(0.5,0.1)))