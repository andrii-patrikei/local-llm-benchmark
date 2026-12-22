import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
# assignment equality check
same=0; tot=0
for s in range(10):
    Wd,_ = som_lab.train_som(Xz, seed=s, init="data")
    Wn,_ = som_lab.train_som(Xz, seed=s, init="normal")
    ad = np.argmin(som_lab.distances(Xz, Wd), axis=1)
    an = np.argmin(som_lab.distances(Xz, Wn), axis=1)
    tot+=1; same += int(np.array_equal(ad,an))
print("identical BMU partition per seed: %d/%d" % (same, tot))
# second seed range
def nu(seeds, **kw):
    v=[]
    for s in seeds:
        W,_ = som_lab.train_som(Xz, seed=s, **kw)
        v.append(som_lab.evaluate(Xz, W, y, 8,5)["nodes_used"])
    return np.array(v)
s2=list(range(100,110))
print("seeds 100-109: data", nu(s2, init="data"), "normal", nu(s2, init="normal"))
print("means: data %.2f normal %.2f" % (nu(s2,init="data").mean(), nu(s2,init="normal").mean()))