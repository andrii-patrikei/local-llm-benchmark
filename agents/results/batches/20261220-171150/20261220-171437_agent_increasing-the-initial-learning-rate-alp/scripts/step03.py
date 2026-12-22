import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

def run(seeds, alpha):
    te = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, alpha=alpha, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        te.append(ev["te"])
    return np.array(te)

sets = {"0-5": list(range(6)), "1-6": list(range(1,7)), "42-47": list(range(42,48))}
for name, seeds in sets.items():
    tb = run(seeds, (0.5,0.01)); th = run(seeds, (0.7,0.01))
    print(name, "base TE", np.round(tb,4), "mean %.4f | hi TE"%tb.mean(),
          np.round(th,4), "mean %.4f | hi>base %d/%d, hi>0.0267 in %d/%d"%(th.mean(),(th>tb).sum(),len(seeds),(th>0.0267).sum(),len(seeds)))

# 20 seeds 0-19 for a better mean estimate
tb = run(list(range(20)), (0.5,0.01)); th = run(list(range(20)), (0.7,0.01))
d = th - tb
print("0-19: base mean %.4f (range %.4f-%.4f), hi mean %.4f (range %.4f-%.4f)" %
      (tb.mean(), tb.min(), tb.max(), th.mean(), th.min(), th.max()))
print("  diff mean %.4f, std %.4f, hi>base %d, hi<base %d, equal %d" %
      (d.mean(), d.std(), (d>0).sum(), (d<0).sum(), (d==0).sum()))
print("  hi>0.0267 in %d/20, base>0.0267 in %d/20" % ((th>0.0267).sum(), (tb>0.0267).sum()))