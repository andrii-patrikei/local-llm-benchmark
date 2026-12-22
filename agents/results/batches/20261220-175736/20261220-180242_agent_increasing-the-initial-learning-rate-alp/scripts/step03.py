from som_lab import load_iris, train_som, evaluate
import numpy as np
X, Xz, y = load_iris()

def run(seed, alpha):
    W, _ = train_som(Xz, alpha=alpha, seed=seed)
    return evaluate(Xz, W, y, 8, 5)

seeds6 = list(range(6))
for label, seeds in [("6 seeds", seeds6), ("30 seeds", list(range(30)))]:
    te_b = []; te_a = []; qe_b = []; qe_a = []
    for s in seeds:
        rb = run(s, (0.5, 0.01))
        ra = run(s, (0.7, 0.01))
        te_b.append(rb['te']); te_a.append(ra['te'])
        qe_b.append(rb['qe']); qe_a.append(ra['qe'])
    te_b = np.array(te_b); te_a = np.array(te_a)
    d = te_a - te_b
    print(label)
    print(" mean TE baseline:", round(te_b.mean(),4), " alpha0.7:", round(te_a.mean(),4))
    print(" per-seed diff (0.7 - 0.5):", np.round(d,4))
    print(" mean diff:", round(d.mean(),4), " sd:", round(d.std(ddof=1),4),
          " #higher:", int((d>0).sum()), " #lower:", int((d<0).sum()), " #equal:", int((d==0).sum()))
    print(" mean QE baseline:", round(np.mean(qe_b),4), " alpha0.7:", round(np.mean(qe_a),4))
    if label == "6 seeds":
        print(" 6-seed mean alpha0.7 TE:", round(te_a.mean(),4), "> 0.0267?", te_a.mean() > 0.0267)
        print(" per-seed TE alpha0.7:", np.round(te_a,4))