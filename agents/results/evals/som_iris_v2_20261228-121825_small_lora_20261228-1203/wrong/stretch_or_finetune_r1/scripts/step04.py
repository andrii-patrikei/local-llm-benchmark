import numpy as np, som_lab
def evaluate(Xz,W,y,rows,cols):
    d2=np.array([som_lab.distances(Xz,W,i) for i in range(150)])
    assign=np.argmin(d2,axis=1)
    return {"qe": som_lab.quantisation_error(d2), "te": som_lab.topographic_error(d2,cols), "nodes_used": int(len(np.unique(assign))), "nodes_total": int(rows*cols), "purity": som_lab.purity(d2,y)}
def evaluate_many(Xz,Ws,y,rows,cols):
    ms=[evaluate(Xz,W,y,rows,cols) for W in Ws]
    return {k: np.array([m[k] for m in ms]) for k in ms[0]}
X,Xz,y=som_lab.load_iris()
print(X.shape,Xz.shape)
W,info=som_lab.train_som(Xz,seed=42)
print("W",W.shape,info)
print("qe",som_lab.quantisation_error(Xz,W),"te",som_lab.topographic_error(Xz,W),"purity",som_lab.purity(Xz,W,y))
print("schedule",som_lab.schedule(0,10000,(0.5,0.01),(3.0,0.5)))
print("W0",som_lab.initial_weights(Xz,8,5,"data",42))
Ws=som_lab.train_many(Xz,[42],steps=20000)
print("20k W",Ws.shape)
print("qe",som_lab.quantisation_error(Xz,Ws))
print("te",som_lab.topographic_error(Xz,Ws))
print("purity",som_lab.purity(Xz,Ws,y))
print("nodes_used",som_lab.nodes_used(Xz,Ws))
print("qe diff (20k-10k)", som_lab.quantisation_error(Xz,Ws)-som_lab.quantisation_error(Xz,W))
print("te diff", som_lab.topographic_error(Xz,Ws)-som_lab.topographic_error(Xz,W))
print("purity diff", som_lab.purity(Xz,Ws,y)-som_lab.purity(Xz,W,y))
print("nodes_used diff", som_lab.nodes_used(Xz,Ws)-som_lab.nodes_used(Xz,W))
print("qe mean", som_lab.quantisation_error(Xz,Ws).mean(), "qe mean 20k", som_lab.quantisation_error(Xz,Ws).mean(), "qe mean 10k", som_lab.quantisation_error(Xz,W).mean())
print("qe SE", som_lab.quantisation_error(Xz,Ws).std(ddof=1)/np.sqrt(len(Ws)))
print("te mean", som_lab.topographic_error(Xz,Ws).mean(), "te mean 20k", som_lab.topographic_error(Xz,Ws).mean())
print("purity mean", som_lab.purity(Xz,Ws,y).mean(), "purity mean 20k", som_lab.purity(Xz,Ws,y).mean())
