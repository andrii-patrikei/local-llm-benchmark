import numpy as np, inspect
import som_lab as som

X, Xz, y = som.load_iris()
W, info = som.train_som(Xz, seed=42)
ev = som.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: ev[k] for k in ("qe","te","nodes_used","purity")})

rows, cols = 8, 5
def refl(W, mode, rows=8, cols=5):
    g = W.reshape(rows, cols, 4)
    if mode == 0: return g.reshape(-1, 4)
    if mode == 1: return g[:, ::-1].reshape(-1, 4)
    if mode == 2: return g[::-1, :].reshape(-1, 4)
    return g[::-1, ::-1].reshape(-1, 4)

def best_rms(W1, W2, rows=8, cols=5):
    return min(float(np.sqrt(np.mean((W1 - refl(W2, m, rows, cols))**2))) for m in range(4))

# hand test: 2x3 grid, 4-dim tiny weights
r, c = 2, 3
Wg = np.arange(24, dtype=float).reshape(2, 3, 4)
W = Wg.reshape(-1, 4)
# identity rms = 0
print("self rms:", best_rms(W, W, r, c))
# W2 = identity, W1 = horizontally flipped W2 -> rms should equal rms of full diff
W2 = np.array([[ [1.0]*4, [2.0]*4, [3.0]*4 ],
                [ [4.0]*4, [5.0]*4, [6.0]*4 ] ]).reshape(-1, 4)
W1 = np.array([[ [3.0]*4, [2.0]*4, [1.0]*4 ],
                [ [6.0]*4, [5.0]*4, [4.0]*4 ] ]).reshape(-1, 4)
manual = np.sqrt(np.mean((np.arange(1.,7).repeat(4) - np.repeat([1.,2.,3.,4.,5.,6.],4))**2))
print("flipped-pair rms:", best_rms(W1, W2, r, c), "manual:", manual)
# vertical flip check
W3 = np.array([[ [4.0]*4, [5.0]*4, [6.0]*4 ],
               [ [1.0]*4, [2.0]*4, [3.0]*4 ] ]).reshape(-1, 4)
print("vert-flip pair rms:", best_rms(W2, W3, r, c), "should equal", manual)
# both flip: W2 vs both-flipped W2 -> also manual (symmetric values)
W4 = np.array([[ [6.0]*4, [5.0]*4, [4.0]*4 ],
               [ [3.0]*4, [2.0]*4, [1.0]*4 ] ]).reshape(-1, 4)
print("both-flip pair rms:", best_rms(W2, W4, r, c), "should equal", manual)
print("alpha*sigma^3 per setting:", {s: 0.01*s**3 for s in (0.8,0.9,1.0,1.1,1.2,1.3)})