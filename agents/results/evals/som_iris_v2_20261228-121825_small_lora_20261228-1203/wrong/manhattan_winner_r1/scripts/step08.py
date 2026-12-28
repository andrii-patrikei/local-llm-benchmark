import numpy as np, som_lab as sl
print(sl.__version__)
X,Xz,y=sl.load_iris()
print("iris", X.shape, y.shape)
seeds=np.arange(200,400)
Ws_eu=sl.train_many(Xz, seeds); res=sl.evaluate_many(Xz, Ws_eu, y, 8, 5)
Ws_man=sl.train_many(Xz, seeds); res=sl.evaluate_many(Xz, Ws_man, y, 8, 5)
d=res["purity"]-res_eu["purity"]
print("seeds200-399 eu mean", res["purity"].mean(), "man mean", res["purity"].mean())
print("paired diff mean", d.mean(), "se", d.std(ddof=1)/np.sqrt(len(d)), "diff>0", int((d>0).sum()), "count", int((d>0).sum()))
