import som_lab, numpy as np
X,Xz,y=som_lab.load_iris()
seeds=list(range(200))
Ws8=som_lab.train_many(Xz, seeds, rows=8, cols=5)
Ws20=som_lab.train_many(Xz, seeds, rows=20, cols=2)
print("shapes", Ws8.shape, Ws20.shape)
e8=som_lab.evaluate_many(Xz, Ws8, y, 8, 5)
e20=som_lab.evaluate_many(Xz, Ws20, y, 20, 2)
for k in ["qe","te","nodes_used","purity"]:
    print(k, "8x5 mean", e8[k].mean(), "20x2 mean", e20[k].mean())
d=e20["qe"]-e8["qe"]; d_te=e20["te"]-e8["te"]
print("paired QE diff (20-8): mean", d.mean(), "se", d.std(ddof=1)/np.sqrt(len(d)), "frac <0", np.mean(d<0))
print("paired TE diff (20-8): mean", d_te.mean(), "se", d_te.std(ddof=1)/np.sqrt(len(d_te)), "frac <0", np.mean(d_te<0))
print("8x5 QE min/max", e8["qe"].min(), e8["qe"].max())
print("20x2 QE min/max", e20["qe"].min(), e20["qe"].max())
