import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(10))
def run(alpha_start, seed):
    W, _ = som_lab.train_som(Xz, alpha=(alpha_start, 0.01), seed=seed)
    return som_lab.evaluate(Xz, W, y, 8, 5)
res = {}
for a in (0.3, 0.5):
    res[a] = [run(a, s) for s in seeds]
for a in (0.3, 0.5):
    qe = np.array([r['qe'] for r in res[a]])
    te = np.array([r['te'] for r in res[a]])
    pu = np.array([r['purity'] for r in res[a]])
    nu = np.array([r['nodes_used'] for r in res[a]])
    print(f"alpha={a}: QE mean {qe.mean():.4f} min {qe.min():.4f} max {qe.max():.4f}")
    print(f"          TE mean {te.mean():.4f}  purity mean {pu.mean():.4f} min {pu.min():.4f}")
    print(f"          nodes_used mean {nu.mean():.2f}")
    print("   per-seed QE:", " ".join(f"{v:.4f}" for v in qe))
    print("   per-seed TE:", " ".join(f"{v:.4f}" for v in te))
    print("   per-seed purity:", " ".join(f"{v:.4f}" for v in pu))
qe03 = np.array([r['qe'] for r in res[0.3]])
qe05 = np.array([r['qe'] for r in res[0.5]])
pu03 = np.array([r['purity'] for r in res[0.3]])
pu05 = np.array([r['purity'] for r in res[0.5]])
dqe = qe03 - qe05
dpu = pu03 - pu05
print("paired QE diff (0.3-0.5):", " ".join(f"{v:+.4f}" for v in dqe))
print(f"QE wins(0.3<0.5): {(dqe<0).sum()}/10, ties {(dqe==0).sum()}, mean diff {dqe.mean():+.4f}, sd {dqe.std(ddof=1):.4f}")
print("paired purity diff (0.3-0.5):", " ".join(f"{v:+.4f}" for v in dpu))
print(f"purity wins(0.3>0.5): {(dpu>0).sum()}/10, ties {(dpu==0).sum()}, mean diff {dpu.mean():+.4f}, sd {dpu.std(ddof=1):.4f}")
# also check purity>=0.96 claim per seed and the 0.3706 threshold
print("alpha=0.3 purity >=0.96 per seed:", (pu03>=0.96).astype(int).tolist(), f"mean {pu03.mean():.4f}")
print("alpha=0.3 mean QE < 0.3706?", qe03.mean() < 0.3706, f"({qe03.mean():.4f})")
print("alpha=0.5 mean QE:", qe05.mean())