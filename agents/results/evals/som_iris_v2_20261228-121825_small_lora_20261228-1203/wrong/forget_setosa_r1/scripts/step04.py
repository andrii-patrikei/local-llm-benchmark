import numpy as np
from som_lab import load_iris, train_som, evaluate_many
X, Xz, y = load_iris()
seeds = list(range(200))
# baseline seed42
W,info=train_som(Xz,seed=42)
print("baseline seed42 qe", evaluate(Xz,W,y,8,5)["qe"], "te", evaluate(Xz,W,y,8,5)["te"])
Ws=[]
for s in seeds:
    W=train_som(Xz,seed=s)
    Ws.append(W)
print("Ws shapes", [W.shape for W in Ws])
# train on 100 non-setosa, 2000 steps, alpha (0.01,0.01), sigma (1.0,1.0)
Xsub=Xz[~y==0]
Ws2=[]
for W in Ws:
    W2=train_som(Xsub, steps=2000, alpha=(0.01,0.01), sigma=(1.0,1.0))
    Ws2.append(W2)
print("Ws2 shapes", [W2.shape for W2 in Ws2])
for W, W2 in zip(Ws, Ws2):
    print(f"seed{W.shape[0]}: W0 equal {np.array_equal(W['W0'], W2['W0'])}")
# own nodes kept
for W, W2 in zip(Ws, Ws2):
    d2=distances(Xz,W)
    assign=np.argmin(d2,axis=1)
    # own nodes: assign==setosa AND no other setosa wins
    uniques=np.unique(assign, return_counts=True)[0]
    kept=np.array([u for u in uniques if counts==1 for u,counts in zip(uniques, np.unique(assign, return_counts=True)[1]) if u in np.where(assign==0)[0]])
    print(f"seed{W.shape[0]}: setosa count {int(np.sum(assign==0))} kept {int(np.sum(kept))} fraction {np.mean(kept/np.sum(assign==0)):.4f} used {np.unique(assign)}")
print("mean fraction over 200 seeds", np.mean([np.mean([np.sum(kept)/np.sum(assign==0)] for W,W2 in zip(Ws, Ws2)])), "seeds with >=0.75", int(np.sum([np.mean([np.sum(kept)/np.sum(assign==0)] for W,W2 in zip(Ws, Ws2))>=0.75]), "/200"))
