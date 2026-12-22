import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
Wd, id_ = train_som(Xz, seed=42, init="data")
Wn, in_ = train_som(Xz, seed=42, init="normal")
print("W0 differ:", not np.allclose(id_['W0'], in_['W0']), "max |W0 diff|", np.abs(id_['W0']-in_['W0']).max())
print("W differ:", not np.allclose(Wd, Wn), "max |W diff|", np.abs(Wd-Wn).max())
print("same sample order:", np.array_equal(id_['sample_idx'], in_['sample_idx']))
print("QE data", evaluate(Xz, Wd, y, 8, 5)['qe'], "QE normal", evaluate(Xz, Wn, y, 8, 5)['qe'])
print("max |W diff| per node:", np.round(np.abs(Wd-Wn).max(axis=1), 4))