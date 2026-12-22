import numpy as np
d5a = np.load("tmp/s05_a.npz"); d5b = np.load("tmp/s05_b.npz")
d2a = np.load("tmp/s02_a.npz"); d2b = np.load("tmp/s02_b.npz")
alphas5 = np.concatenate([d5a["alphas"], d5b["alphas"]])
alphas2 = np.concatenate([d2a["alphas"], d2b["alphas"]])
assert np.array_equal(alphas5, alphas2)
rms5 = np.concatenate([d5a["rms"], d5b["rms"]]).reshape(len(alphas5), 10)
rms2 = np.concatenate([d2a["rms"], d2b["rms"]]).reshape(len(alphas2), 10)
qe5 = np.concatenate([d5a["qe"], d5b["qe"]]).reshape(len(alphas5), 10)
te5 = np.concatenate([d5a["te"], d5b["te"]]).reshape(len(alphas5), 10)
qe2 = np.concatenate([d2a["qe"], d2b["qe"]]).reshape(len(alphas2), 10)
te2 = np.concatenate([d2a["te"], d2b["te"]]).reshape(len(alphas2), 10)

def fit(x, y):
    x = np.log(x); y = np.log(y)
    return np.polyfit(x, y, 1)[0]

# per-seed slopes (7 points each)
sl5 = np.array([fit(alphas5, rms5[:, s]) for s in range(10)])
sl2 = np.array([fit(alphas2, rms2[:, s]) for s in range(10)])
print("per-seed slopes sigma=0.5:", np.round(sl5, 3))
print("per-seed slopes sigma=0.2:", np.round(sl2, 3))
print("mean slopes:", sl5.mean().round(3), sl2.mean().round(3), "diff:", abs(sl5.mean()-sl2.mean()).round(3))

# pooled fits (all 70 points)
print("pooled slope sigma=0.5:", round(fit(np.tile(alphas5,10), rms5.ravel()), 3))
print("pooled slope sigma=0.2:", round(fit(np.tile(alphas2,10), rms2.ravel()), 3))

# per-alpha mean RMS and ratio
print("\nalpha | rms0.5 mean (min-max) | rms0.2 mean (min-max) | ratio of means")
for i, a in enumerate(alphas5):
    r5m, r2m = rms5[i].mean(), rms2[i].mean()
    print(f"{a:6} | {r5m:.5f} ({rms5[i].min():.4f}-{rms5[i].max():.4f}) | {r2m:.5f} ({rms2[i].min():.4f}-{rms2[i].max():.4f}) | {r5m/r2m:.2f}")
# per-seed ratio stats
ratios = rms5 / rms2  # (7,10)
print("\nper-seed ratio: mean of per-seed ratios per alpha:", np.round(ratios.mean(axis=1), 2))
print("all 70 ratios: min", ratios.min().round(2), "max", ratios.max().round(2),
      "frac in [1.5,3]:", ((ratios>=1.5)&(ratios<=3)).mean().round(2))
# QE/TE side effects at alpha=1.0 and 0.001
print("\nQE/TE sigma=0.5 a=0.001:", qe5[0].mean().round(4), te5[0].mean().round(4),
      " a=1.0:", qe5[-1].mean().round(4), te5[-1].mean().round(4))
print("QE/TE sigma=0.2 a=0.001:", qe2[0].mean().round(4), te2[0].mean().round(4),
      " a=1.0:", qe2[-1].mean().round(4), te2[-1].mean().round(4))