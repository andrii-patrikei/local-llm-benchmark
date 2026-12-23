import numpy as np
from movement_lab import vote_links, dist, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)[0]
    ry = np.sort(dist(Ztr, Ztr), axis=1)[:, 10]      # column 0 is the row itself
    D = dist(Zte, Ztr)
    rx = np.sort(D, axis=1)[:, 9]
    s = D / np.sqrt(rx[:, None] * ry[None])
    near = np.argsort(s, axis=1, kind="stable")[:, :15]
    te = []
    for i, n in enumerate(near):
        w = np.exp(-s[i, n] ** 2)                    # = exp(-d^2 / (rx ry))
        te.append(np.bincount(lab[n], weights=w, minlength=7).argmax())
    return lab, np.array(te)

if __name__ == "__main__":
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
