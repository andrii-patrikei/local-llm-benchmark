import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(10)) + [42]
rows_out = {}
for a0 in (0.5, 0.7):
    res = []
    for s in seeds:
        W, info = som_lab.train_som(Xz, alpha=(a0, 0.01), seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        res.append((s, ev['qe'], ev['te'], ev['nodes_used'], ev['purity']))
    rows_out[a0] = res
hdr = f"{'seed':>5} | {'TE@0.5':>7} {'TE@0.7':>7} {'dTE':>8} | {'QE@0.5':>7} {'QE@0.7':>7} {'nodes 0.5':>9} {'nodes 0.7':>9}"
print(hdr)
higher = 0; lower = 0
for (s, q5, t5, n5, p5), (_, q7, t7, n7, p7) in zip(rows_out[0.5], rows_out[0.7]):
    d = t7 - t5
    higher += d > 0; lower += d < 0
    print(f"{s:>5} | {t5:7.4f} {t7:7.4f} {d:+8.4f} | {q5:7.4f} {q7:7.4f} {n5:9d} {n7:9d}")
for a0 in (0.5, 0.7):
    te = np.array([r[2] for r in rows_out[a0]]); qe = np.array([r[1] for r in rows_out[a0]])
    tag = "6 seeds (0-5)"
    print(f"alpha0={a0}: ALL 11 seeds meanTE={te.mean():.4f} sd={te.std(ddof=1):.4f} min={te.min():.4f} max={te.max():.4f} meanQE={qe.mean():.4f}")
    print(f"          first6 meanTE={te[:6].mean():.4f} sd={te[:6].std(ddof=1):.4f} meanQE={qe[:6].mean():.4f}")
d = np.array([r[2] for r in rows_out[0.7]]) - np.array([r[2] for r in rows_out[0.5]])
print(f"paired dTE: all11 mean={d.mean():+.4f} sd={d.std(ddof=1):.4f} min={d.min():+.4f} max={d.max():+.4f}; seeds higher={int((d>0).sum())} lower={int((d<0).sum())} equal={int((d==0).sum())}")
d6 = d[:6]
print(f"paired dTE first6: mean={d6.mean():+.4f} sd={d6.std(ddof=1):.4f}; higher={int((d6>0).sum())}")
print("seed42: TE@0.5=%.4f TE@0.7=%.4f" % (rows_out[0.5][-1][2], rows_out[0.7][-1][2]))