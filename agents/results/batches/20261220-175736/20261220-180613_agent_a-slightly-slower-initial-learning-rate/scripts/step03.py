import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
def run(alpha_start, seed):
    W, _ = som_lab.train_som(Xz, alpha=(alpha_start, 0.01), seed=seed)
    return som_lab.evaluate(Xz, W, y, 8, 5)
res = {a: [run(a, s) for s in range(10, 20)] for a in (0.3, 0.5)}
qe03 = np.array([r['qe'] for r in res[0.3]]); qe05 = np.array([r['qe'] for r in res[0.5]])
pu03 = np.array([r['purity'] for r in res[0.3]]); pu05 = np.array([r['purity'] for r in res[0.5]])
te03 = np.array([r['te'] for r in res[0.3]]); te05 = np.array([r['te'] for r in res[0.5]])
print(f"seeds 10-19: alpha=0.3 QE mean {qe03.mean():.4f}, alpha=0.5 QE mean {qe05.mean():.4f}")
print(f"             purity 0.3 {pu03.mean():.4f} vs 0.5 {pu05.mean():.4f}; TE 0.3 {te03.mean():.4f} vs 0.5 {te05.mean():.4f}")
d = qe03 - qe05
print(f"paired QE diff wins(0.3<0.5): {(d<0).sum()}/10, mean {d.mean():+.4f}, sd {d.std(ddof=1):.4f}")
# combined over 20 seeds
allq03 = np.concatenate([qe03, np.array([run(0.3, s)['qe'] for s in range(0,10)])])
allq05 = np.concatenate([qe05, np.array([run(0.5, s)['qe'] for s in range(0,10)])])
print(f"20 seeds combined: QE 0.3 mean {allq03.mean():.4f}, QE 0.5 mean {allq05.mean():.4f}")
r42 = run(0.3, 42)
print("alpha=0.3 seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in r42.items()})