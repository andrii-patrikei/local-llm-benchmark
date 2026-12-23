import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    near = np.argsort(D, axis=1, kind="stable")[:, :5]
    diff = (Ztr[:, None] - Ztr[near]).reshape(-1, Ztr.shape[1])
    C = diff.T @ diff / len(diff)
    C /= np.trace(C) / len(C)
    w, V = np.linalg.eigh(0.5 * C + 0.5 * np.eye(len(C)))
    M = (V / np.sqrt(w)) @ V.T
    return vote_links(Ztr @ M, Zte @ M, seed, maps=20, size=7, passes=200)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
