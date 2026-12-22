import numpy as np, som_lab as som

rows, cols = 8, 5
def refl(W, mode, rows=8, cols=5):
    g = W.reshape(rows, cols, 4)
    if mode == 0: return g.reshape(-1, 4)
    if mode == 1: return g[:, ::-1].reshape(-1, 4)
    if mode == 2: return g[::-1, :].reshape(-1, 4)
    return g[::-1, ::-1].reshape(-1, 4)

# check node mapping: node (r,c) should map to (r,cols-1-c) under horizontal flip
W = np.zeros(rows*cols)
for r in range(rows):
    for c in range(cols):
        W[r*cols+c] = r*10+c
H = refl(W, 1, rows, cols).reshape(rows, cols)
print("H[0,0]==W(0,cols-1)?", H[0,0] == 0*10+(cols-1))
V = refl(W, 2, rows, cols).reshape(rows, cols)
print("V[0,0]==W(rows-1,0)?", V[0,0] == (rows-1)*10+0)
B = refl(W, 3, rows, cols).reshape(rows, cols)
print("B[0,0]==W(rows-1,cols-1)?", B[0,0] == (rows-1)*10+(cols-1))

def best_rms(W1, W2, rows=8, cols=5):
    return min(float(np.sqrt(np.mean((W1 - refl(W2, m, rows, cols))**2))) for m in range(4))

X, Xz, y = som.load_iris()
sigmas = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
seeds = range(20)
Ws = {}
evs = {}
for s in sigmas:
    Ws[s] = {}
    evs[s] = []
    for sd in seeds:
        W, info = som.train_som(Xz, alpha=(0.5, 0.01), sigma=(3.0, s), seed=sd)
        Ws[s][sd] = W
        evs[s].append(som.evaluate(Xz, W, y, rows, cols))

print(f"{'sig':>5} {'a*s^3':>7} {'medRMS':>7} {'meanRMS':>7} {'p90RMS':>7} {'maxRMS':>7} {'meanQE':>7} {'medQE':>7} {'meanTE':>7}")
med = {}
for s in sigmas:
    pairs = []
    for i in range(20):
        for j in range(i+1, 20):
            pairs.append(best_rms(Ws[s][i], Ws[s][j]))
    pairs = np.array(pairs)
    med[s] = float(np.median(pairs))
    qe = np.array([e['qe'] for e in evs[s]])
    te = np.array([e['te'] for e in evs[s]])
    print(f"{s:5.1f} {0.01*s**3:7.4f} {med[s]:7.3f} {pairs.mean():7.3f} {np.percentile(pairs,90):7.3f} {pairs.max():7.3f} {qe.mean():7.4f} {np.median(qe):7.4f} {te.mean():7.4f}")
np.save('tmp_w.npy', np.array([[Ws[s][sd] for sd in seeds] for s in sigmas]))