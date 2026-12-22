import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds10=list(range(10))
settings={"data":dict(init="data"),"normal0.05":dict(init="normal"),
          "normal2.0":dict(init="normal", init_scale=2.0),"pca":dict(init="pca")}
for name,kw in settings.items():
    nus=[]
    for s in seeds10:
        W,_=som_lab.train_som(Xz, steps=300, seed=s, **kw)
        nus.append(som_lab.evaluate(Xz,W,y,8,5)["nodes_used"])
    print(f"300 steps {name:12s} mean_nu={np.mean(nus):.2f} nu={nus}")