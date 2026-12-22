import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
code = {'setosa':'S','versicolor':'V','virginica':'G'}
yc = np.array([code[s] for s in y])
names = ['S','V','G']

def first_order(order, yy):
    seen=[]
    for i in order:
        if yy[i] not in seen: seen.append(yy[i])
    return tuple(seen)

base = {}
for s in range(10):
    W, info = som_lab.train_som(Xz, seed=s)
    base[s] = (W, info['sample_idx'], som_lab.evaluate(Xz, W, yc, 8, 5))

# ---- 1) proper literal test: 10 seeds x 5 non-identity label permutations ----
n_changed, max_shift, all_ident = 0, 0.0, True
for s in range(10):
    W0, order0, rb = base[s]
    fo0 = first_order(order0, yc)
    for p in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]:
        if p == (0,1,2): continue
        mp = {names[i]: names[p[i]] for i in range(3)}
        yp = np.array([mp[c] for c in yc])
        if first_order(order0, yp) != fo0: n_changed += 1
        Wp, _ = som_lab.train_som(Xz, seed=s)   # labels cannot be passed: training ignores y entirely
        if not np.array_equal(Wp, W0): all_ident = False
        max_shift = max(max_shift, abs(som_lab.evaluate(Xz, Wp, yp, 8, 5)['qe'] - rb['qe']))
print("literal: 50 pairs, first-appearance order changed in %d/50; W bit-identical to baseline in all: %s; max QE shift = %.4f" % (n_changed, all_ident, max_shift))

# ---- 2) second check: full random data permutations (seeds 0-9, 3 each) ----
keep_d, chg_d, keep_te, chg_te = [], [], [], []
for s in range(10):
    W0, order0, rb = base[s]
    fo0 = first_order(order0, yc)
    for k in range(3):
        rng = np.random.default_rng(500 + 10*s + k)
        perm = rng.permutation(150)
        Xp, yp = Xz[perm], yc[perm]
        fo = first_order(order0, yp)
        Wv, _ = som_lab.train_som(Xp, seed=s)
        rv = som_lab.evaluate(Xp, Wv, yp, 8, 5)
        dq, dt = rv['qe']-rb['qe'], rv['te']-rb['te']
        if fo == fo0: keep_d.append(abs(dq)); keep_te.append(abs(dt))
        else: chg_d.append(abs(dq)); chg_te.append(abs(dt))
print("full random perms: order kept n=%d, |dQE| max=%.4f mean=%.4f; order changed n=%d, |dQE| max=%.4f mean=%.4f"
      % (len(keep_d), max(keep_d), np.mean(keep_d), len(chg_d), max(chg_d), np.mean(chg_d)))
print("  |dTE| kept max=%.4f mean=%.4f | changed max=%.4f mean=%.4f" % (max(keep_te), np.mean(keep_te), max(chg_te), np.mean(chg_te)))