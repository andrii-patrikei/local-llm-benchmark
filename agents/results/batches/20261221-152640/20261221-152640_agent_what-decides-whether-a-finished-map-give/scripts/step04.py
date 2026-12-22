import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()
is_set = np.array([s == "setosa" for s in y])
Xns = Xz[~is_set]
e = np.exp(-0.5)
alphaA, alphaB = 0.008/e, 0.004/e

# --- (1) tiny hand-made test of the own-node/share logic ---
# 3 "samples" in 2D, 2 nodes. node0 wins sample0(setosa) and sample1(setosa);
# node1 wins sample2(non-setosa). own nodes = {0}. After "training" to a fake W where
# node0 now also wins the non-setosa sample -> share 0; if unchanged -> share 1.
Wt = np.array([[0.0, 0.0], [5.0, 5.0]])
Xs = np.array([[0.1, 0.0], [0.2, 0.1], [4.9, 5.0]])  # 3 samples
ys = np.array(["setosa", "setosa", "versicolor"])
is_s = np.array([True, True, False])
bm = np.argmin(((Xs[:,None,:]-Wt[None,:,:])**2).sum(2), axis=1)
own = [k for k in np.unique(bm) if np.all(is_s[bm==k])]
print("hand test own nodes:", own, "(expect [0])")
Wt2 = Wt.copy(); Wt2[0] = [4.0, 4.0]  # node0 now wins all three
bm2 = np.argmin(((Xs[:,None,:]-Wt2[None,:,:])**2).sum(2), axis=1)
still = sum(1 for k in own if (bm2==k)[is_s].any() and not (bm2==k)[~is_s].any())
print("hand test share after change:", still/len(own), "(expect 0.0); unchanged:",
      sum(1 for k in own if (bm==k)[is_s].any() and not (bm==k)[~is_s].any())/len(own), "(expect 1.0)")

# --- (2) continuation is not vacuous: weight movement ---
W, _ = som_lab.train_som(Xz, seed=100)
W2, info2 = som_lab.train_som(Xns, steps=2000, alpha=(alphaA,alphaA), sigma=(1.0,1.0),
                              seed=100, init=W)
print("max |W2-W| after A-continuation:", np.abs(W2-W).max().round(4))
bm1 = som_lab.node_species(Xz, W, y); bm2 = som_lab.node_species(Xz, W2, y)
print("samples changing BMU after continuation:", int((bm1!=bm2).sum()), "of 150")
# constant schedule check
a1,s1 = som_lab.schedule(0, 2000, (alphaA,alphaA), (1.0,1.0))
a2,s2 = som_lab.schedule(1999, 2000, (alphaA,alphaA), (1.0,1.0))
print("schedule const:", a1, a2, s1, s2)

# --- (3) robustness: continuation seed shifted by +1000 ---
def share(W, seed, steps, a):
    Wc, _ = som_lab.train_som(Xns, steps=steps, alpha=(a,a), sigma=(1.0,1.0), seed=seed, init=W)
    bm = som_lab.node_species(Xz, Wc, y)
    own, bmb = own_setosa_nodes(W)
    still = sum(1 for k in own if (bm==k)[is_set].any() and not (bm==k)[~is_set].any())
    return still/len(own)

def own_setosa_nodes(W):
    bm = som_lab.node_species(Xz, W, y)
    own = [k for k in np.unique(bm) if np.all(is_set[bm==k])]
    return own, bm

dA, dB, dC = [], [], []
for seed in range(100, 110):
    W, _ = som_lab.train_som(Xz, seed=seed)
    dA.append(share(W, seed+1000, 2000, alphaA))
    dB.append(share(W, seed+1000, 4000, alphaB))
    dC.append(share(W, seed+1000, 2000, alphaB))
dA, dB, dC = map(np.array, (dA, dB, dC))
print("shifted continuation seed: meanA=%.4f meanB=%.4f meanC=%.4f" % (dA.mean(), dB.mean(), dC.mean()))
print("  max|A-B|=%.4f  min C-A=%.4f  seeds |A-B|<=0.15: %d/10  seeds C-A>=0.15: %d/10" %
      (np.abs(dA-dB).max(), (dC-dA).min(), (np.abs(dA-dB)<=0.15).sum(), (dC-dA>=0.15).sum()))

# --- (4) mechanism check: share vs TOTAL pull (pull*steps) at sigma=1, alpha=pull/e^0.5 ---
for total in [4, 8, 16, 32]:
    steps = int(total/0.004)  # use pull 0.004, steps = total/0.004
    vals = []
    for seed in range(100, 105):
        W, _ = som_lab.train_som(Xz, seed=seed)
        vals.append(share(W, seed, steps, 0.004/e))
    print("total pull %4.1f (pull .004 x %5d steps): mean share %.3f over 5 seeds" %
          (total, steps, np.mean(vals)))