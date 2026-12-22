import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
w = [0,1,2,3,4,42]
res = {}
for a0 in (0.5,0.7):
    tes = []
    for s in w:
        W,_ = som_lab.train_som(Xz, alpha=(a0,0.01), seed=s)
        tes.append(som_lab.evaluate(Xz, W, y, 8, 5)['te'])
    res[a0] = np.array(tes)
    print(f"alpha0={a0}: per-seed TE {np.round(tes,4).tolist()} mean={tes and np.mean(tes):.4f}")
d = res[0.7]-res[0.5]
print("window {0,1,2,3,4,42}: meanTE@0.5=%.4f meanTE@0.7=%.4f d=%+.4f sd=%.4f higher=%d" %
      (res[0.5].mean(), res[0.7].mean(), d.mean(), d.std(ddof=1), (d>0).sum()))
print("meanTE@0.7 > 0.0267 ?", res[0.7].mean() > 0.0267)
# also seeds 42 + 1..5 (the set I intended in step04)
w2 = [42,1,2,3,4,5]
r2 = {}
for a0 in (0.5,0.7):
    tes=[som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(a0,0.01), seed=s)[0], y, 8, 5)['te'] for s in w2]
    r2[a0]=tes
    print(f"alpha0={a0} seeds{w2}: meanTE={np.mean(tes):.4f}")