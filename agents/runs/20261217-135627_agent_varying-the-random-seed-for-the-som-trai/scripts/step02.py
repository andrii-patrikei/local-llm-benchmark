import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()

def run_seed(seed, steps=10000, rows=8, cols=5):
    W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, steps=steps, seed=seed)
    r = som_lab.evaluate(Xz, W, y, rows, cols)
    return r['qe'], r['te'], r['nodes_used']

# 5 seeds as per the hypothesis
seeds5 = [0,1,2,3,4]
qes, tes = [], []
for s in seeds5:
    qe, te, nu = run_seed(s)
    qes.append(qe); tes.append(te)
    print(f"seed {s}: QE={qe:.4f} TE={te:.4f} nodes_used={nu}")
qes = np.array(qes); tes = np.array(tes)
print("5-seed mean QE = %.4f, std QE = %.4f" % (qes.mean(), qes.std(ddof=1)))
print("5-seed mean TE = %.4f, std TE = %.4f" % (tes.mean(), tes.std(ddof=1)))
print("std TE > std QE ?", tes.std(ddof=1) > qes.std(ddof=1))

# Robustness: 20 seeds
qes20, tes20 = [], []
for s in range(20):
    qe, te, nu = run_seed(s)
    qes20.append(qe); tes20.append(te)
qes20 = np.array(qes20); tes20 = np.array(tes20)
print("20-seed mean QE = %.4f, std QE = %.4f" % (qes20.mean(), qes20.std(ddof=1)))
print("20-seed mean TE = %.4f, std TE = %.4f" % (tes20.mean(), tes20.std(ddof=1)))
print("20-seed std TE > std QE ?", tes20.std(ddof=1) > qes20.std(ddof=1))
print("TE range:", tes20.min(), "-", tes20.max(), "| QE range:", qes20.min(), "-", qes20.max())