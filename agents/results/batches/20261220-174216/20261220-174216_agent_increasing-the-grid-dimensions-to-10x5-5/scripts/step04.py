import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def te(rows, cols, seed):
    W,_ = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=seed)
    return som_lab.evaluate(Xz, W, y, rows, cols)['te']

# seed 42 for both grids (literal reference)
t42_8 = te(8,5,42); t42_10 = te(10,5,42)
print(f'seed42 TE: 8x5={t42_8:.4f}, 10x5={t42_10:.4f}')

# recompute seed sets for paired stats (recompute, don't retype)
s10 = list(range(10)); s30 = list(range(30))
d10 = np.array([te(10,5,s)-te(8,5,s) for s in s10])
d30 = np.array([te(10,5,s)-te(8,5,s) for s in s30])
for name,d in [('seeds0-9',d10),('seeds0-29',d30)]:
    t = d.mean()/(d.std(ddof=1)/np.sqrt(len(d)))
    print(f'{name}: mean diff={d.mean():.4f}, paired t={t:.2f} (n={len(d)})')
print(f'mean TE 8x5 seeds0-9 = {np.mean([te(8,5,s) for s in s10]):.4f} (already < 0.0267)')