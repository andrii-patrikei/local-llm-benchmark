import numpy as np
from som_lab import load_iris, train_som, train_many, evaluate_many

X, Xz, y = load_iris()
print("shapes", Xz.shape, y.shape)

def run_range(n):
    Ws = train_many(Xz, seeds=range(n))
    res = evaluate_many(Xz, Ws, y, 8, 5)
    return res

# baseline seed 42
W, info = train_som(Xz, seed=42)
print("baseline", {k: round(float(v),4) if isinstance(v,(float,np.floating)) else v for k,v in (evaluate(Xz,W,y,8,5)).items()})

def run_range(n):
    Ws = train_many(Xz, seeds=range(n))
    res = evaluate_many(Xz, Ws, y, 8, 5)
    return res

# 5k seeds paired 0-499
r5 = run_range(5000)
print("5k", {k: round(float(r5[k].mean()),4) for k in r5})
d5 = r5["qe"].mean() - r5["qe"].mean()
print("QE drop 5k->10k:", round(float(d5),4), "SE", round(float(d5).std(ddof=1)/np.sqrt(500),4))

r10 = run_range(10000)
print("10k", {k: round(float(r10[k].mean()),4) for k in r10})
d10 = r10["qe"].mean() - r10["qe"].mean()
print("QE drop 10k->20k:", round(float(d10),4), "SE", round(float(d10).std(ddof=1)/np.sqrt(500),4))

print("diff10-5k:", round(float(d10-d5),4), "SE", round(float((d10-d5).std(ddof=1)/np.sqrt(100)),4))
print("mean drop 5k:", round(float(d5),4), "mean drop 10k:", round(float(d10),4))
print("5k mean >10k mean:", d5 > d10)
