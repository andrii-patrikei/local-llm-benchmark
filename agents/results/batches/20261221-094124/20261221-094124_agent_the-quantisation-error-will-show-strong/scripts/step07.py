import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
seeds = list(range(20))
# reading A monotonicity + 10k-schedule robustness
ok_mono_A = ok_mono_B = 0
C = {}
for s in seeds:
    W, info = som_lab.train_som(Xz, steps=10000, seed=s, record_every=100)
    C[s] = dict(info["qe_trace"])
fs = [(C[s][500]-C[s][2000])/(C[s][500]-C[s][10000]) for s in seeds]
print("10k schedule, frac captured by 2000 of 500->10000 reduction: mean %.3f min %.3f max %.3f n>=0.8 %d/%d" %
      (np.mean(fs), np.min(fs), np.max(fs), sum(f>=0.8 for f in fs), len(fs)))
print("10k mean QE: 500 %.4f 2000 %.4f 10000 %.4f" % (np.mean([C[s][500] for s in seeds]),
      np.mean([C[s][2000] for s in seeds]), np.mean([C[s][10000] for s in seeds])))
# late-vs-early efficiency within 20k runs (per-step reduction)
print("per-step QE drop in 20k runs: 500->2000 %.5f/step, 2000->10000 %.5f/step, 10000->20000 %.5f/step" % (
    np.mean([(C[s][500]-C[s][2000]) if False else 0 for s in seeds]) if False else 0, 0, 0))
A = {}
for s in seeds:
    W, info = som_lab.train_som(Xz, steps=20000, seed=s, record_every=100)
    A[s] = dict(info["qe_trace"])
r1 = np.mean([A[s][500]-A[s][2000] for s in seeds])/1500
r2 = np.mean([A[s][2000]-A[s][10000] for s in seeds])/8000
r3 = np.mean([A[s][10000]-A[s][20000] for s in seeds])/10000
print("20k per-step QE drop: 500-2000 %.5f | 2000-10000 %.5f | 10000-20000 %.5f" % (r1,r2,r3))
print("mean QE 20k run: 2000 %.4f  20000 %.4f ; all seeds QE20000<QE2000:",
      np.mean([A[s][2000] for s in seeds]), np.mean([A[s][20000] for s in seeds]),
      all(A[s][20000] < A[s][2000] for s in seeds))