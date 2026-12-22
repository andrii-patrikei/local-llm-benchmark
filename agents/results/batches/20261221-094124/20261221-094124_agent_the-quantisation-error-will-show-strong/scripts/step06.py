import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
seeds = list(range(20))

A = {}
for s in seeds:
    W, info = som_lab.train_som(Xz, steps=20000, seed=s, record_every=100)
    A[s] = dict(info["qe_trace"])
W, info = som_lab.train_som(Xz, steps=20000, seed=0, record_every=100)
m = som_lab.evaluate(Xz, W, y, 8, 5)
print("trace20000 vs eval equal:", A[0][20000] == m["qe"], m["qe"])

for mid in (2000, 4000, 10000):
    fs = [(A[s][500]-A[s][mid])/(A[s][500]-A[s][20000]) for s in seeds]
    print("A) mid=%5d mean %.3f min %.3f max %.3f n>=0.8 %d/%d" %
          (mid, np.mean(fs), np.min(fs), np.max(fs), sum(f>=0.8 for f in fs), len(fs)))
f2000 = [(A[s][500]-A[s][2000])/(A[s][500]-A[s][20000]) for s in seeds]
print("A) per-seed frac @2000:", [round(f,3) for f in f2000])

B = {}
for s in seeds:
    q = {}
    for steps in (500, 2000, 20000):
        W, info = som_lab.train_som(Xz, steps=steps, seed=s, record_every=steps)
        q[steps] = info["qe_trace"][-1][1]
    B[s] = q
fb = [(q[500]-q[2000])/(q[500]-q[20000]) for q in B.values()]
print("B) separate runs mean %.3f min %.3f max %.3f n>=0.8 %d/%d" %
      (np.mean(fb), np.min(fb), np.max(fb), sum(f>=0.8 for f in fb), len(fb)))
print("B) per-seed:", [round(f,3) for f in fb])
print("B) mean QE 500 %.4f 2000 %.4f 20000 %.4f" % (
    np.mean([q[500] for q in B.values()]), np.mean([q[2000] for q in B.values()]),
    np.mean([q[20000] for q in B.values()])))