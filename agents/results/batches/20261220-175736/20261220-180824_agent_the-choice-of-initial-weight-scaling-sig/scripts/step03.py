from som_lab import load_iris, train_som, evaluate
import numpy as np

X, Xz, y = load_iris()

# how different are W for the non-bit-identical seeds?
for sd in [0,1,2]:
    Wd,_ = train_som(Xz, seed=sd, init="data")
    Wn,_ = train_som(Xz, seed=sd, init="normal")
    print(f"seed {sd}: identical={np.array_equal(Wd,Wn)} max|dW|={np.abs(Wd-Wn).max():.2e}")

# second seed block 10..19
nu_d, nu_n = [], []
for sd in range(10,20):
    Wd,_ = train_som(Xz, seed=sd, init="data")
    Wn,_ = train_som(Xz, seed=sd, init="normal")
    md, mn = evaluate(Xz,Wd,y,8,5), evaluate(Xz,Wn,y,8,5)
    nu_d.append(md['nodes_used']); nu_n.append(mn['nodes_used'])
    if md != mn: print("METRIC MISMATCH seed", sd, md, mn)
print("seeds 10-19: data nu mean", np.mean(nu_d), "normal nu mean", np.mean(nu_n),
      "per-seed diffs", np.array(nu_n)-np.array(nu_d))

# init_scale variants (scaling of initial weights), seeds 0..9
for sc in [0.0, 0.5, 2.0]:
    nus = []
    for sd in range(10):
        W,_ = train_som(Xz, seed=sd, init="normal", init_scale=sc)
        nus.append(evaluate(Xz,W,y,8,5)['nodes_used'])
    print(f"init_scale={sc}: nodes_used per seed {nus}, mean {np.mean(nus)}")