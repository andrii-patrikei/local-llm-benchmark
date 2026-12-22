import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    def build_coassoc(size, n_maps, seed_base):
        S = np.zeros((len(Ztr), len(Ztr)))
        T = np.zeros((len(Zte), len(Ztr)))
        for i in range(n_maps):
            W = train_map(Ztr, seed_base + i, size, passes=100)
            a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / n_maps
            T += Q[np.ix_(b, a)] / n_maps
        return S, T

    # 15 maps at size=7, 15 maps at size=8
    S7, T7 = build_coassoc(7, 15, 1000 * seed)
    S8, T8 = build_coassoc(8, 15, 1000 * seed + 15)

    # Average the two co-association matrices
    S_avg = (S7 + S8) / 2
    T_avg = (T7 + T8) / 2

    # Spectral clustering on averaged matrix
    w, U, d = top_vectors(S_avg, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    # Project test rows into spectral space
    V = unit_rows(T_avg / np.sqrt(np.maximum(T_avg.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)