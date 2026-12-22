import som_lab, numpy as np
exec(open("scripts/step02.py").read().split("# --- verification")[0])  # reuse defs (data, my_train)

def territory(W):
    """nodes claimed by >=1 versicolor/virginica sample, using the 100 v/v samples."""
    b = som_lab.node_species(Xz[vv_idx], W)  # note: node_species uses distances vs W
    return np.unique(b)

def vv_stats(W):
    d2 = som_lab.distances(Xz[vv_idx], W)
    b = np.argmin(d2, axis=1)
    used = np.unique(b)
    mean_dist = float(np.sqrt(d2.min(axis=1)).mean())
    return len(used), mean_dist, len(used) / 100.0

results = {}
for mode in ("skip", "redraw"):
    rows_out = []
    for seed in range(20):
        W, rec = my_train(Xz, seed, lesion=(6000, 8000), mode=mode)
        Nb, db, dens_b = vv_stats(rec["W_before"])
        Na, da, dens_a = vv_stats(rec["W_after"])
        ratio = Na / Nb
        rows_out.append((seed, Nb, Na, ratio, dens_b, dens_a, db, da))
    results[mode] = rows_out
    print(f"--- mode {mode} ---")
    print("seed  N_b  N_a  ratio  dens_b dens_a  mdist_b mdist_a")
    for seed, Nb, Na, ratio, db, da, dbd, dad in rows_out:
        print(f"{seed:4d} {Nb:3d} {Na:3d} {ratio:6.3f}  {db:6.2f} {da:6.2f}  {dbd:6.3f} {dad:6.3f}")
    ratios = np.array([r[3] for r in rows_out])
    print(f"seeds with ratio>=1.5: {(ratios>=1.5).sum()}/20 ; <1.5: {(ratios<1.5).sum()}")
    print(f"ratio mean {ratios.mean():.3f} min {ratios.min():.3f} max {ratios.max():.3f}")
    print(f"N_b mean {np.mean([r[1] for r in rows_out]):.1f}, N_a mean {np.mean([r[2] for r in rows_out]):.1f}")
    print(f"mean vv->BMU dist before {np.mean([r[6] for r in rows_out]):.4f}, after {np.mean([r[7] for r in rows_out]):.4f}")