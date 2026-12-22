import numpy as np, som_lab, json
res = json.load(open('tmp/scan.json'))
X, Xz, y = som_lab.load_iris()

# --- power-law fits of MSD2 vs r (mean over seeds), several readings ---
keys = list(res)
def fit(rs, msds):
    lr = np.log10(rs); lm = np.log10(msds)
    b, a = np.polyfit(lr, lm, 1)
    pred = b*lr + a
    r2 = 1 - ((lm-pred)**2).sum()/((lm-lm.mean())**2).sum()
    return b, r2
rs, ms2, ms1 = [], [], []
for k in keys:
    rs.append(res[k]['r']); ms2.append(np.mean(res[k]['msd2'])); ms1.append(np.mean(res[k]['msd1']))
b2, r22 = fit(rs, ms2); b1, r21 = fit(rs, ms1)
print(f"fit MSD2 vs r: exponent={b2:.3f} R2={r22:.3f}")
print(f"fit MSD1 vs r: exponent={b1:.3f} R2={r21:.3f}")
# unique-r reading (average same-r settings)
from collections import defaultdict
d = defaultdict(list)
for r, m in zip(rs, ms2): d[r].append(m)
ur = sorted(d); um = [np.mean(d[r]) for r in ur]
b3, r23 = fit(ur, um)
print(f"fit unique-r MSD2: exponent={b3:.3f} R2={r23:.3f}; r={ur}")
# MSD vs alpha and sigma separately (log-log linear model)
la = np.array([float(k.split(',')[0]) for k in keys])
ls = np.array([float(k.split(',')[1]) for k in keys])
lm = np.log10(ms2)
A = np.column_stack([np.ones(9), np.log10(la), np.log10(ls)])
c, *_ = np.linalg.lstsq(A, lm, rcond=None)
pred = A@c; print(f"fit logMSD2 = c0 + c1*log(alpha) + c2*log(sigma): alpha-exp={c[1]:.3f}, sigma-exp={c[2]:.3f}")

# --- sub-chunk test: is displacement stationary (random walk) or decaying? ---
for a, s in [(1.0,1.0),(0.5,0.5),(0.1,0.5)]:
    per = [[] for _ in range(4)]
    for seed in range(10):
        W = np.load(f'tmp/base_{seed}.npy')
        for i in range(4):
            Wn, _ = som_lab.train_som(Xz, steps=500, alpha=(a,a), sigma=(s,s), seed=seed, init=W)
            per[i].append(((Wn-W)**2).sum(axis=1).mean()); W = Wn
    print(f"a={a} s={s}: MSD per 500-step chunk = " + " ".join(f"{np.mean(p):.4f}" for p in per))