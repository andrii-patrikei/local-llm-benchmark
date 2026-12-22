import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
rows, cols = 8, 5

def run(init, seeds):
    out = []
    for s in seeds:
        W, _ = train_som(Xz, seed=s, init=init)
        r = evaluate(Xz, W, y, rows=rows, cols=cols)
        out.append((s, r['qe'], r['te'], r['nodes_used'], r['purity']))
    return out

seeds = list(range(10))
for init in ('data', 'normal'):
    res = run(init, seeds)
    te = np.array([r[2] for r in res]); qe = np.array([r[1] for r in res])
    print(f"init={init}: TE per seed {[round(t,4) for t in te]}")
    print(f"  mean TE {te.mean():.4f}  sd {te.std(ddof=1):.4f}  min {te.min():.4f} max {te.max():.4f}")
    print(f"  mean QE {qe.mean():.4f}  sd {qe.std(ddof=1):.4f}  min {qe.min():.4f} max {qe.max():.4f}")
    print(f"  nodes_used {[r[3] for r in res]}, purity mean {np.mean([r[4] for r in res]):.4f}")
    # seed 42 for reference on 'data'
# paired check: seeds where normal < data
d = run('data', seeds); n = run('normal', seeds)
te_d = np.array([r[2] for r in d]); te_n = np.array([r[2] for r in n])
print("paired TE diff (normal-data):", [round(x,4) for x in (te_n-te_d)])
print("mean paired diff", round(float((te_n-te_d).mean()),4), "sd", round(float((te_n-te_d).std(ddof=1)),4))