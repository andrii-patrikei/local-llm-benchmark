import numpy as np, som_lab
def evaluate(Xz,W,y,rows,cols):
    d2=np.array([som_lab.distances(Xz,W,i) for i in range(150)])
    assign=np.argmin(d2,axis=1)
    return {"qe": som_lab.quantisation_error(d2), "te": som_lab.topographic_error(d2,cols), "nodes_used": int(len(np.unique(assign))), "nodes_total": int(rows*cols), "purity": som_lab.purity(d2,y)}
def evaluate_many(Xz,Ws,y,rows,cols):
    ms=[evaluate(Xz,W,y,rows,cols) for W in Ws]
    return {k: np.array([m[k] for m in ms]) for k in ms[0]}
X,Xz,y=som_lab.load_iris()
print("W",som_lab.train_som(Xz,seed=42)["W"].shape)
print("qe",som_lab.quantisation_error(Xz,som_lab.train_som(Xz,seed=42)["W"]))
print("qe",som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[42],steps=20000)))
print("qe diff", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[42],steps=20000))-som_lab.quantisation_error(Xz,som_lab.train_som(Xz,seed=42)["W"]))
print("te",som_lab.topographic_error(Xz,som_lab.train_many(Xz,[42],steps=20000)))
print("purity",som_lab.purity(Xz,som_lab.train_many(Xz,[42],steps=20000),y))
print("nodes_used",som_lab.nodes_used(Xz,som_lab.train_many(Xz,[42],steps=20000)))
print("qe mean", som_lab.quantisation_error(Xz,som_lab.train_many(Xz,[42],steps=20000)).mean(), "purity mean", som_lab.purity(Xz,som_lab.train_many(Xz,[42],steps=20000),y).mean())
