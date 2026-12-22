import numpy as np, som_lab

# baseline check
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("seed42 baseline: QE=%.4f TE=%.4f used=%d purity=%.4f" % (ev['qe'], ev['te'], ev['nodes_used'], ev['purity']))

# seeds 0-9, both settings
res = {}
for tag, alpha in [("base0.5", (0.5, 0.01)), ("slow0.3", (0.3, 0.01))]:
    qe, te, pu = [], [], []
    for s in range(10):
        W, _ = som_lab.train_som(Xz, alpha=alpha, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        qe.append(ev['qe']); te.append(ev['te']); pu.append(ev['purity'])
    res[tag] = (np.array(qe), np.array(te), np.array(pu))

for tag in res:
    qe, te, pu = res[tag]
    print(tag, "QE mean=%.4f sd=%.4f  TE mean=%.4f sd=%.4f  purity mean=%.4f sd=%.4f min=%.4f" %
          (qe.mean(), qe.std(ddof=1), te.mean(), te.std(ddof=1), pu.mean(), pu.std(ddof=1), pu.min()))

bq, bt, bp = res["base0.5"]; sq, st, sp = res["slow0.3"]
d = sq - bq
print("QE diff (0.3 - 0.5) per seed:", np.round(d, 4))
print("QE mean diff=%.4f sd=%.4f  seeds lower with 0.3: %d/10" % (d.mean(), d.std(ddof=1), (d < 0).sum()))
dp = sp - bp
print("purity diff per seed:", np.round(dp, 4), " seeds higher: %d/10" % (dp > 0).sum())
print("purity mean diff=%.5f" % dp.mean())
print("TE mean diff=%.4f seeds worse: %d/10" % ((st - bt).mean(), (st > bt).sum()))
print("slow0.3 purity < 0.96 on seeds:", [s for s in range(10) if sp[s] < 0.96])
print("slow0.3 QE vs 0.3706 per seed:", np.round(sq - 0.3706, 4))