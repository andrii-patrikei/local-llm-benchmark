import numpy as np
import som_lab

# --- corrected tiny hand test ---
Wt = np.array([[0.0, 0.0], [5.0, 5.0]])
Xs = np.array([[0.1, 0.0], [0.2, 0.1], [4.9, 5.0]])
is_s = np.array([True, True, False])
bm = np.argmin(((Xs[:,None,:]-Wt[None,:,:])**2).sum(2), axis=1)
own = [k for k in np.unique(bm) if np.all(is_s[bm==k])]
print("own nodes:", own.tolist(), "(expect [0])")
Wt2 = Wt.copy(); Wt2[1] = [50.0, 50.0]   # node1 far away -> node0 wins ALL 3 samples
bm2 = np.argmin(((Xs[:,None,:]-Wt2[None,:,:])**2).sum(2), axis=1)
print("bm2:", bm2.tolist(), "(expect all 0)")
still = sum(1 for k in own if (bm2==k)[is_s].any() and not (bm2==k)[~is_s].any())
print("share after change:", still/len(own), "(expect 0.0)")
still0 = sum(1 for k in own if (bm==k)[is_s].any() and not (bm==k)[~is_s].any())
print("share unchanged:", still0/len(own), "(expect 1.0)")

# --- raw counts for A vs B, seeds 100-109 (same seeds as main run) ---
X, Xz, y = som_lab.load_iris()
is_set = np.array([s == "setosa" for s in y])
Xns = Xz[~is_set]
e = np.exp(-0.5)
alphaA, alphaB = 0.008/e, 0.004/e
cntA, cntB, cntC, nown = [], [], [], []
for seed in range(100, 110):
    W, _ = som_lab.train_som(Xz, seed=seed)
    bm = som_lab.node_species(Xz, W, y)
    own = [k for k in np.unique(bm) if np.all(is_set[bm==k])]
    nown.append(len(own))
    for lst, steps, a in ((cntA,2000,alphaA),(cntB,4000,alphaB),(cntC,2000,alphaB)):
        Wc, _ = som_lab.train_som(Xns, steps=steps, alpha=(a,a), sigma=(1.0,1.0), seed=seed, init=W)
        b2 = som_lab.node_species(Xz, Wc, y)
        lst.append(sum(1 for k in own if (b2==k)[is_set].any() and not (b2==k)[~is_set].any()))
cntA, cntB, cntC = map(np.array,(cntA,cntB,cntC)); nown=np.array(nown)
print("n_own per seed:", nown.tolist())
print("kept counts A:", cntA.tolist())
print("kept counts B:", cntB.tolist())
print("kept counts C:", cntC.tolist())
shA, shB, shC = cntA/nown, cntB/nown, cntC/nown
print("mean shares A=%.4f B=%.4f C=%.4f" % (shA.mean(), shB.mean(), shC.mean()))
print("per-seed |A-B| max=%.4f ; per-seed C-A min=%.4f" % (np.abs(shA-shB).max(), (shC-shA).min()))