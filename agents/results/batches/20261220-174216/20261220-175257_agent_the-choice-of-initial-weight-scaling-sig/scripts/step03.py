import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds10 = list(range(10))
settings = {"data":dict(init="data"), "normal0.05":dict(init="normal"),
            "normal0.5":dict(init="normal", init_scale=0.5),
            "normal2.0":dict(init="normal", init_scale=2.0),
            "uniform0.05":dict(init="uniform"), "pca":dict(init="pca")}
out={}
for name,kw in settings.items():
    nus=[];qes=[];tes=[]
    for s in seeds10:
        W,_=som_lab.train_som(Xz, seed=s, **kw)
        r=som_lab.evaluate(Xz,W,y,8,5); nus.append(r["nodes_used"]); qes.append(r["qe"]); tes.append(r["te"])
    out[name]=(np.mean(nus), nus, np.mean(qes), np.mean(tes))
    print(f"{name:13s} mean_nu={np.mean(nus):.2f} nu={nus} mean_qe={np.mean(qes):.4f} mean_te={np.mean(tes):.4f}")
# paired diff normal vs data per seed
print("paired nu diff (normal0.05 - data), per seed:", np.array(out["normal0.05"][1])-np.array(out["data"][1]))
# short training where init might matter: 300 steps
for name,kw in settings.items():
    nus=[som_lab.evaluate(*som_lab.train_som(Xz, steps=300, seed=s, **kw)[:1], y,8,5)["nodes_used"] for s in seeds10]
    print(f"300 steps {name:13s} mean_nu={np.mean(nus):.2f} nu={nus}")