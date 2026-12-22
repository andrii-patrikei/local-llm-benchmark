import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

def run(alpha, seed):
    W, _ = som_lab.train_som(Xz, alpha=alpha, seed=seed)
    return som_lab.evaluate(Xz, W, y, 8, 5)

for tag, alpha in [("a0.3", (0.3, 0.01)), ("a0.5", (0.5, 0.01))]:
    evs = [run(alpha, s) for s in range(30)]
    qe = np.array([e["qe"] for e in evs]); pu = np.array([e["purity"] for e in evs]); te = np.array([e["te"] for e in evs])
    globals()[tag] = (qe, pu, te)
    print(tag, "30 seeds: mean QE=%.4f sd=%.4f | mean purity=%.4f sd=%.4f | mean TE=%.4f" %
          (qe.mean(), qe.std(ddof=1), pu.mean(), pu.std(ddof=1), te.mean()))

qe3, pu3, te3 = a0_3 if False else (None,None,None)
qe3, pu3, te3 = a03 if False else (qe3,pu3,te3)
qe3, pu3, te3 = a03 if False else (None,None,None)
# fix names
qe3, pu3, te3 = globals()["a0.3"]; qe5, pu5, te5 = globals()["a0.5"]
d_qe = qe3 - qe5; d_pu = pu3 - pu5
print("30-seed paired diff (a0.3-a0.5) QE: mean %.4f sd %.4f | lower on %d/30" %
      (d_qe.mean(), d_qe.std(ddof=1), (d_qe<0).sum()))
print("30-seed paired diff purity: mean %.4f | higher on %d/30, equal %d, lower %d" %
      (d_pu.mean(), (d_pu>0).sum(), (d_pu==0).sum(), (d_pu<0).sum()))
print("mean purity a0.3 >= 0.96 (30 seeds)?", pu3.mean() >= 0.96, "value %.4f" % pu3.mean())
print("mean QE a0.3 < 0.3706 (30 seeds)?", qe3.mean() < 0.3706, "value %.4f" % qe3.mean())
print("mean QE a0.5 (30 seeds) = %.4f" % qe5.mean())
