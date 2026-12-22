import os, numpy as np
print(sorted(os.listdir("tmp")))
alphas = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
def fit(x, y): return np.polyfit(np.log(x), np.log(y), 1)[0]
all5 = np.concatenate([np.load("tmp/s05_a.npz")["rms"], np.load("tmp/s05_b.npz")["rms"]])
all2 = np.concatenate([np.load("tmp/s02_a.npz")["rms"], np.load("tmp/s02_b.npz")["rms"]])
extra = [f for f in os.listdir("tmp") if "seeds1019" in f]
for f in extra:
    print("extra file:", f, np.load(os.path.join("tmp", f)).shape)
e5 = np.load(os.path.join("tmp", [f for f in extra if "0.5" in f][0]))
e2 = np.load(os.path.join("tmp", [f for f in extra if "0.2" in f][0]))
all5 = np.concatenate([all5, e5.ravel()]); all2 = np.concatenate([all2, e2.ravel()])
R5, R2 = all5.reshape(7,20), all2.reshape(7,20)
sl5 = np.array([fit(alphas, R5[:, s]) for s in range(20)])
sl2 = np.array([fit(alphas, R2[:, s]) for s in range(20)])
diff = np.abs(sl5 - sl2)
print("20 seeds per setting")
print("slope sigma=0.5: mean %.3f range (%.3f, %.3f)" % (sl5.mean(), sl5.min(), sl5.max()))
print("slope sigma=0.2: mean %.3f range (%.3f, %.3f)" % (sl2.mean(), sl2.min(), sl2.max()))
print("|slope diff|: mean %.3f, seeds with diff>0.2: %d/20" % (diff.mean(), (diff>0.2).sum()))
print("pooled slope 0.5:", round(fit(np.repeat(alphas,20), R5.ravel()),3),
      " pooled 0.2:", round(fit(np.repeat(alphas,20), R2.ravel()),3))
ratios = R5 / R2
print("mean RMS ratio (0.5/0.2) per alpha:", np.round(ratios.mean(axis=1),2))
print("alpha=1.0 ratio: mean %.2f, seeds <1.1: %d/20" % (ratios[-1].mean(), (ratios[-1]<1.1).sum()))
print("alpha=0.001 ratio: mean %.2f, seeds >3: %d/20" % (ratios[0].mean(), (ratios[0]>3).sum()))
print("frac of 140 ratios in [1.5,3]:", ((ratios>=1.5)&(ratios<=3)).mean().round(2))
print("mean RMS sigma=0.5:", np.round(R5.mean(axis=1),5))
print("mean RMS sigma=0.2:", np.round(R2.mean(axis=1),5))