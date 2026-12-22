import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
tb, ta = [], []
for s in range(13, 25):
    Wb, _ = som_lab.train_som(Xz, seed=s)
    Wa, _ = som_lab.train_som(Xz, alpha=(0.7, 0.01), seed=s)
    tb.append(som_lab.evaluate(Xz, Wb, y, 8, 5)['te'])
    ta.append(som_lab.evaluate(Xz, Wa, y, 8, 5)['te'])
tb = np.array(tb); ta = np.array(ta)
print("seeds 13-24: mean TE 0.5:", round(tb.mean(),4), " 0.7:", round(ta.mean(),4))
print("diffs:", np.round(ta-tb,4), " higher/equal/lower:", (ta>tb).sum(), (ta==tb).sum(), (ta<tb).sum())
# other 6-seed sets
for name, seeds in [("seeds 0-5", range(0,6)), ("seeds 42-47", range(42,48))]:
    b = np.array([som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=s)[0], y,8,5)['te'] for s in seeds])
    a = np.array([som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.7,0.01), seed=s)[0], y,8,5)['te'] for s in seeds])
    print(name, "mean TE baseline:", round(b.mean(),4), " a=0.7:", round(a.mean(),4))