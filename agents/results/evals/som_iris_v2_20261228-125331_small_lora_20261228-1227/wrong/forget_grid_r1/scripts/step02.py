import numpy as np, som_lab as sl
X, Xz, y = sl.load_iris()
setosa = np.where(y == 'setosa')[0]
print("setosa count", len(setosa), "non-setosa", Xz.shape[0]-len(setosa))
seeds = list(range(200))
Ws8 = sl.train_many(Xz, seeds, rows=8, cols=5)
Ws16 = sl.train_many(Xz, seeds, rows=16, cols=10)
print("shapes", Ws8.shape, Ws16.shape)

def continue_train(W, steps=2000, alpha=(0.013, 0.013), sigma=(1.0, 1.0)):
    return sl.train_som(Xz, steps=steps, alpha=alpha, sigma=sigma, init=W)

W8_c = np.stack([continue_train(W) for W in Ws8])
W16_c = np.stack([continue_train(W) for W in Ws16])
print("continued shapes", W8_c.shape, W16_c.shape)

# own nodes on all 150
def own_share(W, setosa_idx):
    d2 = sl.distances(Xz, W)
    bmus = sl.node_species(Xz, W, y)
    # node owns setosa if it wins all setosa and no other species
    wins = np.zeros(W.shape[0], dtype=bool)
    for s in setosa_idx:
        wins |= (bmus == s)
    owns = wins & ~np.any(bmus != s, axis=0)
    return owns.sum() / W.shape[0]

s8 = np.array([own_share(W, setosa) for W in Ws8_c])
s16 = np.array([own_share(W, setosa) for W in Ws16_c])
print("8x5 own shares mean", s8.mean(), "sd", s8.std(ddof=1))
print("16x10 own shares mean", s16.mean(), "sd", s16.std(ddof=1))
diff = s16 - s8
print("paired diff mean", diff.mean(), "SE", diff.std(ddof=1)/np.sqrt(len(diff)), "median", np.median(diff))
print("seeds 16>8 count", int((diff>0).sum()), "/", len(diff), "equal", int((diff==0).sum()), "16<8", int((diff<0).sum()))
print("share ranges 8x5", s8.min(), s8.max(), "16x10", s16.min(), s16.max())

# also QE/TE of continued maps for side effects
print("QE 8x5 mean", sl.evaluate_many(Xz, Ws8_c, y, 16, 10)['qe'].mean(), "TE", sl.evaluate_many(Xz, Ws8_c, y, 16, 10)['te'].mean())
print("QE 16x10 mean", sl.evaluate_many(Xz, Ws16_c, y, 16, 10)['qe'].mean(), "TE", sl.evaluate_many(Xz, Ws16_c, y, 16, 10)['te'].mean())
print("purity 8x5 mean", sl.evaluate_many(Xz, Ws8_c, y, 16, 10)['purity'].mean())
print("purity 16x10 mean", sl.evaluate_many(Xz, Ws16_c, y, 16, 10)['purity'].mean())
