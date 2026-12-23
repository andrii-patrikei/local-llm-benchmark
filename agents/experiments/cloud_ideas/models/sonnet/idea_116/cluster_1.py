import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    start, _ = kmeans(unit_rows(U), 7, seed)
    rs = np.sqrt(np.maximum(S.sum(1), 1e-12))
    A = S / np.outer(rs, rs)
    H = np.eye(7)[start] + 0.2
    H *= np.sqrt(A.sum() / (H @ H.sum(0)).sum())
    for _ in range(300):
        H = H * (0.5 + 0.5 * (A @ H) / (H @ (H.T @ H) + 1e-12))
    lab = (H / np.maximum(np.linalg.norm(H, axis=0), 1e-12)).argmax(1)
    score = np.full((len(Zte), 7), -np.inf)
    for g in range(7):
        m = lab == g
        if m.any():
            score[:, g] = T[:, m].mean(1) / np.sqrt(max(S[np.ix_(m, m)].mean(), 1e-12))
    if __name__ == "__main__":
        print("sizes", np.bincount(lab, minlength=7).tolist(), "moved %d" % (lab != start).sum())
    return lab, score.argmax(1)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
