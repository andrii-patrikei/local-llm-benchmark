import numpy as np, som_lab as sl
X, Xz, y = sl.load_iris()
setosa = np.where(y == 'setosa')[0]
Ws8 = sl.train_many(Xz, list(range(200)), rows=8, cols=5)
Ws16 = sl.train_many(Xz, list(range(200)), rows=16, cols=10)
def cont(W, rows, cols):
    return sl.train_som(Xz, steps=2000, alpha=(0.013, 0.013), sigma=(1.0, 1.0), init=W, rows=rows, cols=cols)[0]
W8_c = np.stack([cont(W, 8, 5) for W in Ws8])
W16_c = np.stack([cont(W, 16, 10) for W in Ws16])
def own(W, idx):
    d2 = sl.distances(Xz, W); bmus = sl.node_species(Xz, W, y)
    wins = np.zeros(W.shape[0], dtype=bool)
    for s in idx: wins |= (bmus == s)
    owns = wins & ~np.any(bmus != s, axis=0)
    return owns.sum() / W.shape[0]
s8 = np.array([own(W, setosa) for W in W8_c])
s16 = np.array([own(W, setosa) for W in W16_c])
print("8x5 mean", s8.mean(), "sd", s8.std(ddof=1), "min/max", s8.min(), s8.max())
print("16x10 mean", s16.mean(), "sd", s16.std(ddof=1), "min/max", s16.min(), s16.max())
d=s16-s8
print("diff mean", d.mean(), "SE", d.std(ddof=1)/np.sqrt(len(d)), "median", np.median(d))
print("16>8", int((d>0).sum()), "equal", int((d==0).sum()), "16<8", int((d<0).sum()))
print("QE 8x5", sl.evaluate_many(Xz, W8_c, y, 16, 10)['qe'].mean(), "TE", sl.evaluate_many(Xz, W8_c, y, 16, 10)['te'].mean())
print("QE 16x10", sl.evaluate_many(Xz, W16_c, y, 16, 10)['qe'].mean(), "TE", sl.evaluate_many(Xz, W16_c, y, 16, 10)['te'].mean())
print("purity 8x5", sl.evaluate_many(Xz, W8_c, y, 16, 10)['purity'].mean(), "purity 16x10", sl.evaluate_many(Xz, W16_c, y, 16, 10)['purity'].mean())
