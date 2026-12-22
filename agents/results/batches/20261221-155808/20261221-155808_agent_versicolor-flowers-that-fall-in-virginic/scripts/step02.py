import som_lab, numpy as np
X,Xz,y = som_lab.load_iris()
W,info = som_lab.train_som(Xz, seed=42)
d = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: round(v,4) if isinstance(v,float) else v for k,v in d.items()})
print("bmus sample", info['bmus'][:5], "W0", info['W0'].shape)