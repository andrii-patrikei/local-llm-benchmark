import numpy as np, som_lab
X,Xz,y=som_lab.load_iris()
seeds=list(range(200))
Ws_small=som_lab.train_many(Xz, seeds, sigma=(3.0,0.5))
Ws_big=som_lab.train_many(Xz, seeds, sigma=(5.0,0.5))
print("qe_small mean",Ws_small["qe"].mean(), "qe_big mean",Ws_big["qe"].mean())
print("te_small mean",Ws_small["te"].mean(), "te_big mean",Ws_big["te"].mean())
diff=Ws_big["te"]-Ws_small["te"]
print("te diff mean",diff.mean(), "se",diff.std(ddof=1)/np.sqrt(len(seeds)), "median",np.median(diff), "frac big>small",np.mean(diff>0))
print("purity_small mean",Ws_small["purity"].mean(), "purity_big mean",Ws_big["purity"].mean())
print("nodes_used_small mean",Ws_small["nodes_used"].mean(), "nodes_used_big mean",Ws_big["nodes_used"].mean())
print("te_seed42_small",Ws_small["te"][42],"te_seed42_big",Ws_big["te"][42])
print("qe_seed42_small",Ws_small["qe"][42],"qe_seed42_big",Ws_big["qe"][42])
