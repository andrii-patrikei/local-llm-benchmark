import numpy as np, som_lab
def evaluate(Xz,W,y,rows,cols):
    d2=np.array([som_lab.distances(Xz,W,i) for i in range(150)])
    return {"qe": som_lab.quantisation_error(d2), "te": som_lab.topographic_error(d2,cols), "nodes_used": int(len(np.unique(assign))), "nodes_total": int(rows*cols), "purity": som_lab.purity(d2,y)}
def evaluate_many(Xz,Ws,y,rows,cols):
    ms=[evaluate(Xz,W,y,rows,cols) for W in Ws]
    return {k: np.array([m[k] for m in ms]) for k in ms[0]}
X,Xz,y=som_lab.load_iris()
print("baseline", som_lab.quantisation_error(Xz,som_lab.train_som(Xz,seed=42)["W"]), "te", som_lab.topographic_error(Xz,som_lab.train_som(Xz,seed=42)["W"]))
print("200 seeds 0-199 baseline", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[0,199],seed=42))["qe"].mean())
print("200 seeds 0-199 20k", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[0,199],steps=20000))["qe"].mean())
print("200 seeds 0-199 10k", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[0,199],seed=42))["qe"].mean())
print("diff 20k-10k", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[0,199],steps=20000))["qe"]-som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[0,199],seed=42))["qe"])
Ws=som_lab.train_many(Xz,[0,199],steps=20000)
print("20k W",Ws.shape,"te",som_lab.topographic_error(Xz,Ws))
print("purity",som_lab.purity(Xz,Ws,y).mean())
print("200 seeds 20k", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[42,199],steps=20000))["qe"].mean())
print("200 seeds 10k", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[42,199],seed=42))["qe"].mean())
