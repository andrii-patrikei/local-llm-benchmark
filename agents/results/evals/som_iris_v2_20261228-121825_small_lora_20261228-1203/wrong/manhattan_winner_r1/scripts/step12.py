import numpy as np, som_lab as sl
print([x for x in dir(sl) if 'evaluate' in x.lower()])
print([x for x in dir(sl) if 'train_many' in x.lower()])
X,Xz,y=sl.load_iris()
seeds=np.arange(200,400)
Ws_eu=sl.train_many(Xz, seeds); res=sl.evaluate_many(Xz, Ws_eu, y, 8, 5)
print("eu purity", res["purity"].mean(), "eu qe", res["qe"].mean())
Ws_man=sl.train_many(Xz, seeds); res=sl.evaluate_many(Xz, Ws_man, y, 8, 5)
print("man purity", res["purity"].mean(), "man qe", res["qe"].mean())
d=res["purity"]-res_eu["purity"]
print("paired diff mean", d.mean(), "se", d.std(ddof=1)/np.sqrt(len(d)), "diff>0", int((d>0).sum()), "count", int((d>0).sum()))
