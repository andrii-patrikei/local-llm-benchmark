import numpy as np, som_lab as sl
X, Xz, y = sl.load_iris()
setosa = np.where(y == 'setosa')[0]
print("setosa", setosa)
Ws8 = sl.train_many(Xz, list(range(200)), rows=8, cols=5)
print("Ws8", Ws8.shape)
W8_c = np.stack([sl.train_som(Xz, steps=2000, alpha=(0.013,0.013), sigma=(1.0,1.0), init=W, rows=8, cols=5)[0] for W in Ws8])
print("W8_c", W8_c.shape)
d2=W8_c[0]; print("d2", d2.shape); bmus=sl.node_species(Xz, W8_c[0], y); print("bmus", bmus.shape); print("bmus==0", (bmus==0).shape); print("np.any(bmus!=0)", np.any(bmus!=0))
print("wins", np.zeros(40, dtype=bool).shape)
print("bmus==0 broadcast", (bmus==0).shape, "with wins", (np.zeros(40, dtype=bool)==0).shape)
