import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
Ws = som_lab.train_many(Xz, range(10000), threads=4, alpha=(0.013,0.013), sigma=(1.0,1.0))
print("Ws shape", Ws.shape)
print("Ws[0] == Ws[0] ", np.array_equal(Ws[0], Ws[0]))
