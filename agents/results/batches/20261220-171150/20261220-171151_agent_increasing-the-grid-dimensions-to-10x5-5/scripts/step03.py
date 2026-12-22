import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()

def per_seed(rows, cols, seeds):
    out = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
        d2 = som_lab.distances(Xz, W)
        mm = som_lab.evaluate(Xz, W, y, rows, cols)
        assign = np.argmin(d2, axis=1)
        nm = {}
        for k,l in zip(assign,y): nm.setdefault(k,Counter())[l]+=1
        nm = {k:c.most_common(1)[0][0] for k,c in nm.items()}
        # versicolor/virginica confusion: samples of vv species assigned to node majority of other
        vv = y!="setosa"
        conf = np.mean([nm[a]!=(l) for a,l in zip(assign,y) if l!="setosa"])
        # 1st vs 2nd node disagreement within vv species
        srt = np.argsort(d2,axis=1)
        b1,b2 = srt[:,0],srt[:,1]
        r1,c1 = b1//cols, b1%cols; r2,c2 = b2//cols, b2%cols
        nbr = (abs(r1-r2)<=1) & (abs(c1-c2)<=1)
        out.append((mm["te"], mm["purity"], conf))
    return np.array(out)

a = per_seed(8,5,range(10)); b = per_seed(10,5,range(10))
te8, te10 = a[:,0], b[:,0]
d = te10 - te8
print("paired TE diff (10x5 - 8x5), seeds0-9:", np.round(d,4).tolist())
print("mean diff %.4f, sd %.4f, #10x5 better: %d/10" % (d.mean(), d.std(), (d<0).sum()))
print("10x5 TE mean %.4f, 8x5 TE mean %.4f" % (te10.mean(), te8.mean()))
print("vv misassignment fraction: 8x5 %.4f, 10x5 %.4f" % (a[:,2].mean(), b[:,2].mean()))
print("purity: 8x5 %.4f, 10x5 %.4f" % (a[:,1].mean(), b[:,1].mean()))
# seed 42 comparison too
W8,_ = som_lab.train_som(Xz, rows=8, cols=5, seed=42)
W10,_ = som_lab.train_som(Xz, rows=10, cols=5, seed=42)
print("seed42: 8x5 TE %.4f, 10x5 TE %.4f" % (som_lab.evaluate(Xz,W8,y,8,5)["te"], som_lab.evaluate(Xz,W10,y,10,5)["te"]))