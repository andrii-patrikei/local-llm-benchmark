import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
B, N = [], []
for sd in range(1, 21):
    m1 = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.5,0.01), seed=sd)[0], y, 8, 5)
    m2 = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.7,0.01), seed=sd)[0], y, 8, 5)
    B.append(m1['te']); N.append(m2['te'])
B=np.array(B); N=np.array(N)
print("per-seed TE base :", " ".join("%.3f"%v for v in B))
print("per-seed TE 0.7  :", " ".join("%.3f"%v for v in N))
print("20-seed mean TE: base %.4f  0.7 %.4f  diff %+.4f  sd(base)=%.4f sd(0.7)=%.4f"
      % (B.mean(), N.mean(), N.mean()-B.mean(), B.std(ddof=1), N.std(ddof=1)))
print("up %d, down %d, tied %d" % ((N>B).sum(), (N<B).sum(), (N==B).sum()))
for lo,hi,name in [(0,6,"seeds1-6"),(6,12,"seeds7-12"),(10,16,"seeds11-16"),(16,20,"seeds17-20")]:
    print("%s mean TE: %.4f -> %.4f" % (name, B[lo:hi].mean(), N[lo:hi].mean()))