import numpy as np
import json, csv

def load():
    with open('digits.csv', newline='') as f:
        r = csv.reader(f)
        header = next(r)
        X = []
        for row in r:
            if not row:
                continue
            X.append([float(v) for v in row[:64]])
    return np.array(X, dtype=np.float64)

def winners(X, W):
    # squared Euclidean distances, argmin gives smallest index on tie
    # X: (600,64), W: (N,64)
    # Use formula; clip tiny negatives
    x2 = np.sum(X*X, axis=1)  # 600
    w2 = np.sum(W*W, axis=1)  # N
    d2 = w2[None, :] + x2[:, None] - 2.0 * (X @ W.T)
    return np.argmin(d2, axis=1)

def train_stage(X, W, R, a, b):
    n = int(round(np.sqrt(W.shape[0])))
    assert n*n == W.shape[0]
    coords = np.array([(i//n, i%n) for i in range(n*n)], dtype=np.float64)  # N x2
    for t in range(R):
        if R == 1:
            s = a
        else:
            s = a + (b - a) * t / (R - 1)
        win = winners(X, W)  # 600
        wcoords = coords[win]  # 600 x2
        # grid distances N x 600
        # d2 = ||coords||^2 + ||wcoords||^2 -2 coords @ wcoords.T
        c2 = np.sum(coords*coords, axis=1)
        wc2 = np.sum(wcoords*wcoords, axis=1)
        d2 = c2[:, None] + wc2[None, :] - 2.0 * (coords @ wcoords.T)
        weights = np.exp(-d2 / (2.0 * s * s))  # N x 600
        denom = np.sum(weights, axis=1)
        W = (weights @ X) / denom[:, None]
    return W

def initial(X, N):
    idx = [(i * X.shape[0]) // N for i in range(N)]
    return X[idx].copy()

def grow(W, old_n, new_n):
    # new node (r,c) <- old (floor(r/2), floor(c/2))
    Wold = W.reshape(old_n, old_n, 64)
    out = np.empty((new_n, new_n, 64), dtype=np.float64)
    for r in range(new_n):
        for c in range(new_n):
            out[r, c] = Wold[r//2, c//2]
    return out.reshape(new_n*new_n, 64)

def evaluate(X, W):
    win = winners(X, W)
    diff = X - W[win]
    dist = np.sqrt(np.sum(diff*diff, axis=1))
    err = float(np.mean(dist))
    empty = int(W.shape[0] - np.unique(win).size)
    return err, empty

def main():
    X = load()
    assert X.shape == (600, 64), X.shape

    # Normal
    Wn = train_stage(X, initial(X, 256), 40, 8.0, 0.5)
    err_n, empty_n = evaluate(X, Wn)

    # Growing
    W = train_stage(X, initial(X, 16), 10, 2.0, 0.5)
    W = grow(W, 4, 8)
    W = train_stage(X, W, 10, 2.0, 0.5)
    W = grow(W, 8, 16)
    Wg = train_stage(X, W, 10, 2.0, 0.5)
    err_g, empty_g = evaluate(X, Wg)

    # Rival
    Wr = train_stage(X, initial(X, 256), 13, 8.0, 0.5)
    err_r, empty_r = evaluate(X, Wr)

    results = {
        "work_normal": 40 * 600 * 256,
        "work_growing": 10*600*16 + 10*600*64 + 10*600*256,
        "work_rival": 13 * 600 * 256,
        "error_normal": err_n,
        "error_growing": err_g,
        "error_rival": err_r,
        "empty_normal": empty_n,
        "empty_growing": empty_g,
        "empty_rival": empty_r,
    }
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(results)

if __name__ == '__main__':
    main()
