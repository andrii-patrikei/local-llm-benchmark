import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
B, N, BQ, NQ = [], [], [], []
for sd in range(1, 21):
    m1 = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.5,0.01), seed=sd)[0], y, 8, 5)
    m2 = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.7,0.01), seed=sd)[0], y, 8, 5)
    B.append(m1['te']); N.append(m2['te']); BQ.append(m1['qe']); NQ.append(m2['qe'])
B=np.array(B); N=np.array(N); BQ=np.array(BQ); NQ=np.array(NQ)
print("20-seed mean QE: %.4f -> %.4f" % (BQ.mean(), NQ.mean()))
print("20-seed mean TE: %.4f -> %.4f diff %+.4f" % (B.mean(), N.mean(), N.mean()-B.mean()))
above = []
for i in range(15):
    mb, mn = B[i:i+6].mean(), N[i:i+6].mean()
    if mn > 0.0267: above.append((i+1, i+6, round(mb,4), round(mn,4)))
print("6-seed sliding blocks with mean TE(0.7) > 0.0267:", above)
print("total sliding blocks: 15")