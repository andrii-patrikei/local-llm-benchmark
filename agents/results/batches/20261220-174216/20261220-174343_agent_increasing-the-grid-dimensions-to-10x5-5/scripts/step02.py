import numpy as np
from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()
seeds = list(range(10, 30))
te8, te10, qe8, qe10 = [], [], [], []
for sd in seeds:
    for (rows, cols), tel, qel in [((8,5), te8, qe8), ((10,5), te10, qe10)]:
        W, _ = train_som(Xz, rows=rows, cols=cols, seed=sd)
        m = evaluate(Xz, W, y, rows, cols)
        tel.append(m["te"]); qel.append(m["qe"])
te8, te10, qe8, qe10 = map(np.array, (te8, te10, qe8, qe10))
d = te10 - te8
print("seeds 10-29: TE 8x5 mean %.4f, 10x5 mean %.4f" % (te8.mean(), te10.mean()))
print("paired diff mean %.4f std %.4f; 10x5 lower %d/20, ties %d" % (d.mean(), d.std(ddof=1), (d<0).sum(), (d==0).sum()))
print("QE 8x5 %.4f, 10x5 %.4f; 10x5 lower in %d/20" % (qe8.mean(), qe10.mean(), (qe10<qe8).sum()))

# combined 30 seeds summary
te8_all = np.array(te8); te10_all = np.array(te10)
d_all = te10_all - te8_all
print("combined 30 seeds: TE 8x5 %.4f vs 10x5 %.4f; diff mean %.4f; 10x5 lower %d/30" %
      (te8_all.mean(), te10_all.mean(), d_all.mean(), (d_all<0).sum()))
