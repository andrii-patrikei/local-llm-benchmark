import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
Ws20k=sl.train_many(Xz, range(200), steps=20000)
m20k=sl.evaluate_many(Xz, Ws20k, y, 8, 5)
Wscont=[]
for s in range(200):
    W,info=sl.train_som(Xz, seed=s, steps=10000, alpha=(0.01,0.01), sigma=(0.5,0.5), init=Ws20k[s])
    Wscont.append(W)
Wscont=np.stack(Wscont)
mcont=sl.evaluate_many(Xz, Wscont, y, 8, 5)
for k in ["qe","te","purity","nodes_used"]:
    print(k, "20k mean", round(float(m20k[k].mean()),4), "cont mean", round(float(mcont[k].mean()),4))
d=mcont["qe"]-m20k["qe"]
print("QE diff cont-20k mean", round(float(d.mean()),4), "se", round(float(d.std(ddof=1)/np.sqrt(len(d))),4), "n_cont_lower", int((d<0).sum()), "n_cont_higher", int((d>0).sum()), "n_equal", int((d==0).sum()))
print("TE diff mean", round(float((mcont["te"]-m20k["te"]).mean()),4), "Purity diff mean", round(float((mcont["purity"]-m20k["purity"]).mean()),4))
print("20k QE median", round(float(np.median(m20k["qe"])),4), "cont QE median", round(float(np.median(mcont["qe"])),4))
print("20k QE min/max", float(m20k["qe"].min()), float(m20k["qe"].max()))
print("cont QE min/max", float(mcont["qe"].min()), float(mcont["qe"].max()))
