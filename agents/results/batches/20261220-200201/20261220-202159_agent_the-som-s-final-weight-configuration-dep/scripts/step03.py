import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
code = {'setosa':'S','versicolor':'V','virginica':'G'}
yc = np.array([code[s] for s in y])

def first_order(order, yy):
    seen=[]
    for i in order:
        if yy[i] not in seen: seen.append(yy[i])
    return tuple(seen)

# ---- toy check of the swap logic (hand-worked) ----
yt = np.array(['S','G','S','G'])            # 4 pts, order below
ot = np.array([0,2,1,3])
print("toy base order:", first_order(ot,yt))            # expect (S,G)
xp = yt.copy(); xp[[0,1]] = yt[[1,0]]                    # swap rows 0,1
print("toy after swap rows0,1:", first_order(ot,xp))     # expect (G,S)

# ---- baseline + literal label-permutation test (seeds 0-9) ----
res_base = {}
for s in range(10):
    W, info = som_lab.train_som(Xz, seed=s)
    res_base[s] = (W, info['sample_idx'], som_lab.evaluate(Xz, W, yc, 8, 5))

perms = [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]  # permutations of species identities
print("\nLiteral reading (permute labels y only; train_som never sees y):")
s0 = 0
W0, order0, rb = res_base[s0]
fo0 = first_order(order0, yc)
for p in perms:
    yp = yc[np.array(p)[yc]] if False else np.array([yc2 for yc2 in [yc]])  # placeholder
# do it cleanly:
lit_diffs = []
for s in range(10):
    W0, order0, rb = res_base[s]
    fo0 = first_order(order0, yc)
    for p in perms:
        if p == (0,1,2): continue
        yp = np.array([{'S':'S','V':'V','G':'G'}[x] for x in yc])
        yp = np.where(yc=='S','SGV'[p[1]] if False else yp, yp)
# simpler: relabel via mapping
maps = {}
for p in perms:
    if p==(0,1,2): continue
    m = {'S':['S','V','G'][0],'V':['S','V','G'][1],'G':['S','V','G'][2]}
    # permutation p maps species i -> species p[i] in list [S,V,G]
    names=['S','V','G']
    mp = {names[i]: names[p[i]] for i in range(3)}
    yp = np.array([mp[c] for c in yc])
    fo = first_order(order0, yp)
    changed = (fo != fo0)
    # training with permuted labels == same call (y unused): W bit-identical
    Wrep, _ = som_lab.train_som(Xz, seed=s)
    same = np.array_equal(Wrep, W0)
    lit_diffs.append((changed, 0.0 if same else 1.0))
n_changed = sum(1 for c,_ in lit_diffs if c)
print("seed0 first_order:", "".join(fo0), "| 50 (seed,perm) pairs: order-changed=%d, QE shift all exactly 0=%s"
      % (n_changed, all(abs(d)<=1e-12 for _,d in lit_diffs)))

# ---- data-level reading: permute rows of Xz so first-appearance order changes/preserved ----
def within_species_shuffle(Xz, yy, s):
    rng = np.random.default_rng(1000+s)
    Xp = Xz.copy()
    for sp in set(yy):
        idx = np.where(yy==sp)[0]
        Xp[idx] = Xz[rng.permutation(idx)]
    return Xp

def swap_rows(Xz, i, j):
    Xp = Xz.copy(); Xp[[i,j]] = Xz[[j,i]]
    return Xp

print("\nData-level reading (seeds 0-9, 3 permutations each):")
print("seed | baseQE | keep-order(dQE, dTE) | swap->2nd-first(dQE, dTE) | swap->3rd-first(dQE, dTE)")
keep_d, c1_d, c2_d = [], [], []
for s in range(10):
    W0, order0, rb = res_base[s]
    j = {sp: np.argmax(order0==np.where(yc==sp)[0][0]*0 + 0) for sp in []}  # noop
    # first-appearance positions
    pos = {}
    for jj, i in enumerate(order0):
        if yc[i] not in pos: pos[yc[i]] = jj
    fo0 = tuple(sorted(pos, key=lambda k: pos[k]))
    i1, i2, i3 = order0[pos[fo0[0]]], order0[pos[fo0[1]]], order0[pos[fo0[2]]]
    variants = {}
    variants['keep'] = (within_species_shuffle(Xz, yc, s), yc)
    v1 = swap_rows(Xz, i1, i2); y1 = yc.copy(); y1[[i1,i2]] = yc[[i2,i1]]
    variants['swap12'] = (v1, y1)
    v2 = swap_rows(Xz, i1, i3); y2 = yc.copy(); y2[[i1,i3]] = yc[[i3,i1]]
    variants['swap13'] = (v2, y2)
    line = "s%-2d | %.4f |" % (s, rb['qe'])
    for key in ['keep','swap12','swap13']:
        Xp, yp = variants[key]
        fo = first_order(order0, yp)
        Wv, _ = som_lab.train_som(Xp, seed=s)
        rv = som_lab.evaluate(Xp, Wv, yp, 8, 5)
        dq, dt = rv['qe']-rb['qe'], rv['te']-rb['te']
        line += " %s dQE=%+.4f dTE=%+.4f fo=%s |" % (key, dq, dt, "".join(fo))
        if key=='keep': keep_d.append(abs(dq))
        elif key=='swap12': c1_d.append(abs(dq))
        else: c2_d.append(abs(dq))
    print(line)
print("\nsummary |dQE|: keep-order max=%.4f mean=%.4f | swap12 min=%.4f mean=%.4f | swap13 min=%.4f mean=%.4f"
      % (max(keep_d), np.mean(keep_d), min(c1_d), np.mean(c1_d), min(c2_d), np.mean(c2_d)))