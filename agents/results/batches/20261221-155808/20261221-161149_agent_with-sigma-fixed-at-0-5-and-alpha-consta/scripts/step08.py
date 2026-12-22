import numpy as np
d5a = np.load("tmp/s05_a.npz"); d5b = np.load("tmp/s05_b.npz")
d2a = np.load("tmp/s02_a.npz"); d2b = np.load("tmp/s02_b.npz")
alphas = np.concatenate([d5a["alphas"], d5b["alphas"]])
rms5 = np.concatenate([d5a["rms"], d5b["rms"]]).reshape(7, 10)
rms2 = np.concatenate([d2a["rms"], d2b["rms"]]).reshape(7, 10)
def fit(x, y): return np.polyfit(np.log(x), np.log(y), 1)[0]
print("pooled slope sigma=0.5:", round(fit(np.repeat(alphas,10), rms5.ravel()), 3))
print("pooled slope sigma=0.2:", round(fit(np.repeat(alphas,10), rms2.ravel()), 3))
sl5 = np.array([fit(alphas, rms5[:, s]) for s in range(10)])
sl2 = np.array([fit(alphas, rms2[:, s]) for s in range(10)])
diff = sl5 - sl2
print("per-seed slope diff (0.5 - 0.2):", np.round(diff, 3))
print("diff mean:", diff.mean().round(3), "all negative?", (diff < 0).all(), "max:", diff.max().round(3))
ratios = rms5 / rms2
print("ratio at alpha=1.0 per seed:", np.round(ratios[-1], 2))
print("ratio at alpha=0.001 per seed:", np.round(ratios[0], 2))
print("frac of 70 ratios outside [1.5,3]:", ((ratios<1.5)|(ratios>3)).mean().round(2))