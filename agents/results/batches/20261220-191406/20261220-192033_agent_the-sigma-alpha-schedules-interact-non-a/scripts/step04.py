import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()

def run_many(alpha, sigma, seeds):
    qe, te = [], []
    for s in seeds:
        W, _ = train_som(Xz, alpha=alpha, sigma=sigma, seed=s)
        ev = evaluate(Xz, W, y, 8, 5)
        qe.append(ev["qe"]); te.append(ev["te"])
    return np.array(qe), np.array(te)

seeds = list(range(25))
qc, tc = run_many((0.5,0.05),(3.0,1.0), seeds)   # (c)
qd, td = run_many((0.5,0.02),(3.0,0.75), seeds)  # (d)
qe_, te_ = run_many((0.5,0.05),(3.0,0.5), seeds) # (e)
for name,(q,t) in {"(c)":(qc,tc),"(d)":(qd,td),"(e)":(qe_,te_)}.items():
    print(name, "QE mean %.4f  TE mean %.4f" % (q.mean(), t.mean()),
          " TE min %.4f max %.4f" % (t.min(), t.max()))
for nm in "cde":
    np.save("tmp/q%s.npy"%nm, eval("q"+nm)); np.save("tmp/t%s.npy"%nm, eval("t"+nm))

qa=np.load("tmp/qa.npy"); ta=np.load("tmp/ta.npy")
qb=np.load("tmp/qb.npy"); tb=np.load("tmp/tb.npy")
for nm,q,t in [("c",qc,tc),("d",qd,td),("e",qe_,te_)]:
    dq=q-qa; dt=t-ta
    print("(%s) vs (a): dQE mean %+.4f sd %.4f | dTE mean %+.4f sd %.4f | seeds TE better: %d/25"
          % (nm, dq.mean(), dq.std(), dt.mean(), dt.std(), (dt<0).sum()))
print("(b) vs (a): dQE mean %+.4f | dTE mean %+.4f" % ((qb-qa).mean(),(tb-ta).mean()))