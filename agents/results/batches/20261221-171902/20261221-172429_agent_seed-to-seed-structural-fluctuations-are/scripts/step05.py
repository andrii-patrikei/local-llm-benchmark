import numpy as np, som_lab as som

rows, cols = 8, 5
def refl(W, mode):
    g = W.reshape(rows, cols, 4)
    if mode == 1: return g[:, ::-1].reshape(-1, 4)
    if mode == 2: return g[::-1, :].reshape(-1, 4)
    if mode == 3: return g[::-1, ::-1].reshape(-1, 4)
    return g.reshape(-1, 4)

def best_rms(W1, W2):
    return min(float(np.sqrt(np.mean((W1 - refl(W2, m))**2))) for m in range(4))

X, Xz, y = som.load_iris()
sigmas = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
allW = np.load('tmp_w.npy', allow_pickle=True).item()

# train seeds 20-39
for s in sigmas:
    for sd in range(20, 40):
        W, _ = som.train_som(Xz, alpha=(0.5, 0.01), sigma=(3.0, s), seed=sd)
        allW[s][sd] = W

print(f"{'sig':>5} {'med40':>7} {'med0-19':>7} {'med20-39':>7} {'mean40':>7}")
med40 = {}
for s in sigmas:
    p40, p1, p2 = [], [], []
    for i in range(40):
        for j in range(i+1, 40):
            d = best_rms(allW[s][i], allW[s][j])
            p40.append(d)
            (p1 if i < 20 and j < 20 else (p2 if i >= 20 and j >= 20 else [])).append(d)
    med40[s] = float(np.median(p40))
    print(f"{s:5.1f} {med40[s]:7.4f} {np.median(p1):7.4f} {np.median(p2):7.4f} {np.mean(p40):7.4f}")

# independent metric: per-seed spread of QE and TE (need evals for 20-39)
print(f"{'sig':>5} {'SD_QE':>7} {'IQR_QE':>7} {'SD_TE':>7} {'meanTE':>7}")
for s in sigmas:
    qe, te = [], []
    for sd in range(40):
        ev = som.evaluate(Xz, allW[s][sd], y, rows, cols)
        qe.append(ev['qe']); te.append(ev['te'])
    qe = np.array(qe); te = np.array(te)
    print(f"{s:5.1f} {qe.std():7.4f} {np.percentile(qe,75)-np.percentile(qe,25):7.4f} {te.std():7.4f} {te.mean():7.4f}")

# ratio checks: endpoint vs peak
print("med40(0.8)/med40(1.3) =", med40[0.8]/med40[1.3])
print("max/min of med40:", max(med40.values()), min(med40.values()))
print("monotone decreasing over 40 seeds:", all(med40[sigmas[i]] > med40[sigmas[i+1]] for i in range(5)))
print("monotone decreasing over seeds 0-19 (from prior run): 0.136>0.115>0.095>0.069>0.057>0.054")