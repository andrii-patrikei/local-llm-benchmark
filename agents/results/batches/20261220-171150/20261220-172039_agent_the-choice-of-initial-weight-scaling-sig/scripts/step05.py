import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
# 1) exact comparison data vs normal at defaults, seed 42
Wd,id = som_lab.train_som(Xz, seed=42, init="data")
Wn,in_ = som_lab.train_som(Xz, seed=42, init="normal")
print("W0 diff max = %.3e ; final W diff max = %.3e"%(np.abs(id["W0"]-in_["W0"]).max(), np.abs(Wd-Wn).max()))
print("final W identical:", np.array_equal(Wd,Wn))
print("sample order identical:", np.array_equal(id["sample_idx"], in_["sample_idx"]))
print("eval data:", som_lab.evaluate(Xz,Wd,y,8,5))
print("eval normal:", som_lab.evaluate(Xz,Wn,y,8,5))
# 2) does scaling matter with fewer steps? 5 seeds, steps=500 and 2000
seeds=list(range(300,305))
for steps in [500, 2000, 10000]:
    for init,sc in [("data",0.05),("normal",0.05),("normal",1.0),("uniform",1.0)]:
        nu=[]
        for s in seeds:
            W,_=som_lab.train_som(Xz, seed=s, steps=steps, init=init, init_scale=sc)
            nu.append(som_lab.evaluate(Xz,W,y,8,5)['nodes_used'])
        print("steps=%5d %-7s scale=%.2f nodes_used=%s mean=%.1f"%(steps,init,sc,nu,np.mean(nu)))