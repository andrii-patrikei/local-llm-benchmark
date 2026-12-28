import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
print("counts", {v:int((y==v).sum()) for v in np.unique(y)})
Ws=sl.train_many(Xz, range(200))
for W in Ws:
    d2=sl.distances(Xz,W)
    assign=np.argmin(d2,axis=1)
    maj={}
    for a in np.unique(assign):
        _,c=np.unique(y[assign==a],return_counts=True)
        maj[a]=c.max()
    if any(maj[v]==0 for v in np.unique(assign)):
        print("mis found", np.sum(maj)==0, assign[:20])
print("all 200 purity", sl.evaluate_many(Xz,Ws,y,8,5)['purity'])
