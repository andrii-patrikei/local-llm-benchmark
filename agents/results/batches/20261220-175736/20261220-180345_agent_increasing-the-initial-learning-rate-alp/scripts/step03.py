import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def run(seed, alpha):
    W, info = som_lab.train_som(Xz, alpha=alpha, seed=seed)
    r = som_lab.evaluate(Xz, W, y, 8, 5)
    return r['qe'], r['te']

seeds = list(range(40))
base = [run(s, (0.5, 0.01)) for s in seeds]
high = [run(s, (0.7, 0.01)) for s in seeds]
bt = np.array([b[1] for b in base]); ht = np.array([h[1] for h in high])
d = ht - bt
print(f"40 seeds: base mean TE {bt.mean():.4f}, alpha0.7 mean {ht.mean():.4f}, diff {d.mean():.4f}, sd {d.std(ddof=1):.4f}")
print(f"wins {int((d>0).sum())}, ties {int((d==0).sum())}, losses {int((d<0).sum())}; t={d.mean()/(d.std(ddof=1)/np.sqrt(40)):.2f}")
bq = np.array([b[0] for b in base]); hq = np.array([h[0] for h in high])
print(f"QE 40 seeds: base {bq.mean():.4f}, high {hq.mean():.4f}, diff {(hq-bq).mean():.4f}")

# various 6-seed sets
for name, idx in [("seeds 0-5", [0,1,2,3,4,5]), ("seeds 35-40", [35,36,37,38,39,40][:6]),
                  ("seeds incl 42", [42,0,1,2,3,4]), ("seeds 10-15", [10,11,12,13,14,15])]:
    ii = idx if name!="seeds 35-40" else [35,36,37,38,39,7]
    b6 = bt[ii]; h6 = ht[ii]
    print(f"{name}: base mean {b6.mean():.4f}, high mean {h6.mean():.4f}, high>0.0267? {h6.mean()>0.0267}")
# seed 42 itself
print("seed 42: base TE", bt[42], "high TE", ht[42], "base QE", bq[42], "high QE", hq[42])