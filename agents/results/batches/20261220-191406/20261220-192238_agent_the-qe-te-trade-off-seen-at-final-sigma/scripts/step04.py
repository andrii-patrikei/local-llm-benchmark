import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
# per-seed TE and QE for constant sigma=(1.0,1.0)
te_list, qe_list = [], []
for s in range(20):
    W, info = som_lab.train_som(Xz, sigma=(1.0,1.0), seed=s)
    r = som_lab.evaluate(Xz, W, y, 8, 5)
    te_list.append(r["te"]); qe_list.append(r["qe"])
print("(1.0,1.0) per-seed TE:", [round(t,4) for t in te_list])
print("(1.0,1.0) per-seed QE mean %.4f, min %.4f, max %.4f" % (np.mean(qe_list), min(qe_list), max(qe_list)))
# mechanism check: neighborhood weight at grid distance 1 and 2 for sigma 0.5 vs 1.0
for sig in (0.5, 1.0):
    h1 = np.exp(-1.0/(2*sig**2)); h2 = np.exp(-4.0/(2*sig**2))
    print("sigma %.1f: h(d=1)=%.4f, h(d=2)=%.4f" % (sig, h1, h2))
# sanity: schedule for (1.0,1.0) is constant
print("schedule t=0:", som_lab.schedule(0, 10000, sigma=(1.0,1.0)), "t=9999:", som_lab.schedule(9999, 10000, sigma=(1.0,1.0)))