import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
seeds=np.arange(200)  # 0..199
Ws_eu=sl.train_many(Xz, seeds)
res_eu=sl.evaluate_many(Xz, Ws_eu, y, 8, 5)
print("eu purity mean", res_eu["purity"].mean(), "std", res_eu["purity"].std(ddof=1), "min", res_eu["purity"].min(), "max", res_eu["purity"].max())
Ws_man=sl.train_many(Xz, seeds)
res_man=sl.evaluate_many(Xz, Ws_man, y, 8, 5)
print("man purity mean", res_man["purity"].mean(), "std", res_man["purity"].std(ddof=1), "min", res_man["purity"].min(), "max", res_man["purity"].max())
d=res_man["purity"]-res_eu["purity"]
print("paired diff mean", d.mean(), "se", d.std(ddof=1)/np.sqrt(len(d)), "median", np.median(d))
print("seeds diff>0", int((d>0).sum()), "/200", "diff>0 mean", d.mean(), "diff>0 count", int((d>0).sum()))
print("qe diff mean", (res_eu["qe"]-res_man["qe"]).mean())
print("te diff mean", (res_eu["te"]-res_man["te"]).mean())
# also 200 seeds 1-200 check robustness
seeds2=np.arange(1,201)
Ws_eu2=sl.train_many(Xz, seeds2); res_eu2=sl.evaluate_many(Xz, Ws_eu2, y, 8, 5)
Ws_man2=sl.train_many(Xz, seeds2); res_man2=sl.evaluate_many(Xz, Ws_man2, y, 8, 5)
d2=res_man2["purity"]-res_eu2["purity"]
print("seeds1-200 paired diff mean", d2.mean(), "se", d2.std(ddof=1)/np.sqrt(len(d2)), "seeds diff>0", int((d2>0).sum()))
