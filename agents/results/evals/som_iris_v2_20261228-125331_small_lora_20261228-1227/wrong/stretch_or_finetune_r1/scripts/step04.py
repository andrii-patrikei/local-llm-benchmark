import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
Ws20k=sl.train_many(Xz, range(200,400), steps=20000)
m20k=sl.evaluate_many(Xz, Ws20k, y, 8, 5)
Wscont=[]
for s in range(200,400):
    W,info=sl.train_som(Xz, seed=s, steps=10000, alpha=(0.01,0.01), sigma=(0.5,0.5), init=Ws20k[s-200])
    Wscont.append(W)
Wscont=np.stack(Wscont)
mcont=sl.evaluate_many(Xz, Wscont, y, 8, 5)
d=mcont["qe"]-m20k["qe"]
print("200-399 QE 20k mean", round(float(m20k["qe"].mean()),4), "cont mean", round(float(mcont["qe"].mean()),4))
print("diff mean", round(float(d.mean()),4), "se", round(float(d.std(ddof=1)/np.sqrt(len(d))),4), "lower", int((d<0).sum()), "higher", int((d>0).sum()))
print("TE diff mean", round(float((mcont["te"]-m20k["te"]).mean()),4), "purity diff mean", round(float((mcont["purity"]-m20k["purity"]).mean()),4))
