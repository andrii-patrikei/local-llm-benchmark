import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
def perm(kind):
    k = np.arange(40); r, c = k // cols, k % cols
    if kind=="h": return r*cols + (cols-1-c)
    if kind=="v": return (rows-1-r)*cols + c
    if kind=="r180": return (rows-1-r)*cols + (cols-1-c)
    return k
from collections import Counter
cnt = Counter(); te_d40=[]; te_p40=[]
for s in range(40):
    Wd,_ = som_lab.train_som(Xz, seed=s, init="data")
    Wp,_ = som_lab.train_som(Xz, seed=s, init="pca")
    te_d40.append(som_lab.evaluate(Xz,Wd,y,rows,cols)["te"])
    te_p40.append(som_lab.evaluate(Xz,Wp,y,rows,cols)["te"])
    if np.array_equal(Wd,Wp): cnt["identical"]+=1
    else:
        found = None
        for kind in ("h","v","r180"):
            if np.array_equal(Wp[[perm(kind)[k] for k in range(40)]], Wd):
                found = kind; break
        cnt[found or "no simple grid symmetry"]+=1
print("weight relation over 40 seeds:", dict(cnt))
te_d40=np.array(te_d40); te_p40=np.array(te_p40)
print(f"40 seeds TE: data std={te_d40.std(ddof=1):.4f}, pca std={te_p40.std(ddof=1):.4f}, ratio={te_p40.std(ddof=1)/te_d40.std(ddof=1):.3f}, arrays identical={np.array_equal(te_d40,te_p40)}")