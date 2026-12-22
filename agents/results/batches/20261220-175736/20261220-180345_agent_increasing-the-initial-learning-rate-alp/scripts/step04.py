import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def run(seed, alpha):
    W, info = som_lab.train_som(Xz, alpha=alpha, seed=seed)
    r = som_lab.evaluate(Xz, W, y, 8, 5)
    return r['qe'], r['te']

seeds = list(range(41))  # includes 42
base = [run(s, (0.5, 0.01)) for s in seeds]
high = [run(s, (0.7, 0.01)) for s in seeds]
bt = {s: base[i][1] for i,s in enumerate(seeds)}
ht = {s: high[i][1] for i,s in enumerate(seeds)}
print("seed42: base TE %.4f, high TE %.4f | base QE %.4f, high QE %.4f" %
      (bt[42], ht[42], base[42][0], high[42][0]))

for name, ss in [("seeds 0-5",[0,1,2,3,4,5]), ("seeds 36-41",[36,37,38,39,40,41]),
                 ("incl 42: 42,0-4",[42,0,1,2,3,4]), ("seeds 10-15",[10,11,12,13,14,15]),
                 ("seeds 20-25",[20,21,22,23,24,25])]:
    b6 = np.array([bt[s] for s in ss]); h6 = np.array([ht[s] for s in ss])
    print(f"{name}: base mean {b6.mean():.4f}, high mean {h6.mean():.4f}, "
          f"high>0.0267? {h6.mean()>0.0267}, high>base? {h6.mean()>b6.mean()}")

# 41-seed overall
a = np.array([bt[s] for s in seeds]); b = np.array([ht[s] for s in seeds]); d = b-a
print(f"41 seeds: base {a.mean():.4f}, high {b.mean():.4f}, diff {d.mean():.4f}, sd {d.std(ddof=1):.4f}, t={d.mean()/(d.std(ddof=1)/np.sqrt(41)):.2f}")
print("wins", int((d>0).sum()), "ties", int((d==0).sum()), "losses", int((d<0).sum()))