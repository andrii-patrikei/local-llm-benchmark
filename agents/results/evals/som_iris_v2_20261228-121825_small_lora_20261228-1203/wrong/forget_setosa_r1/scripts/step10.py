import numpy as np
from som_lab import load_iris, train_som, distances
X, Xz, y = load_iris()
seeds=list(range(200))
W=train_som(Xz,seed=42)
print("baseline seed42", evaluate(Xz,W,y,8,5))
Ws=[]
for s in seeds:
    W=train_som(Xz,seed=s)
    Ws.append(W)
Ws2=[]
for W in Ws:
    Xsub=Xz[~y==0]
    W2=train_som(Xsub, steps=2000, alpha=(0.01,0.01), sigma=(1.0,1.0))
    Ws2.append(W2)
for W,W2 in zip(Ws, Ws2):
    d2=distances(Xz,W)
    assign=np.argmin(d2,axis=1)
    uniques=np.unique(assign, return_counts=True)[0]
    kept=np.array([u for u in uniques if counts==1 for u,counts in zip(uniques, np.unique(assign, return_counts=True)[1]) if u in np.where(assign==0)[0]])
    print(f"seed{W.shape[0]}: kept {int(np.sum(kept))} fraction {np.mean(kept/np.sum(assign==0)):.4f} used {np.unique(assign)}")
mean=np.mean([np.sum(kept)/np.sum(assign==0) for W,W2 in zip(Ws, Ws2)])
print("mean fraction over 200 seeds", mean, "seeds >=0.75", int(np.sum([np.sum(kept)/np.sum(assign==0) for W,W2 in zip(Ws, Ws2) if np.mean(kept/np.sum(assign==0)>=0.75])), "/200"))
print("W0 equal", np.array_equal(W['W0'], W2['W0']))
print("Ws2 W0 equal", np.array_equal(W2['W0'], W2['W0']))
