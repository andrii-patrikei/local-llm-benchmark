import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()

# baseline reproduction
W, _ = train_som(Xz, seed=42)
ev = evaluate(Xz, W, y, 8, 5)
print("seed42 baseline:", {k: round(v,4) for k,v in ev.items()})

def run_many(alpha, sigma, seeds):
    qe, te = [], []
    for s in seeds:
        W, _ = train_som(Xz, alpha=alpha, sigma=sigma, seed=s)
        ev = evaluate(Xz, W, y, 8, 5)
        qe.append(ev["qe"]); te.append(ev["te"])
    return np.array(qe), np.array(te)

seeds = list(range(25))
qa, ta = run_many((0.5,0.01),(3.0,0.5), seeds)   # (a)
qb, tb = run_many((0.5,0.01),(3.0,1.0), seeds)   # (b)
for name,(q,t) in {"(a)":(qa,ta),"(b)":(qb,tb)}.items():
    print(name, "QE mean %.4f  TE mean %.4f" % (q.mean(), t.mean()),
          " TE min %.4f max %.4f" % (t.min(), t.max()))
np.save("tmp/qa.npy", qa); np.save("tmp/ta.npy", ta)
np.save("tmp/qb.npy", qb); np.save("tmp/tb.npy", tb)