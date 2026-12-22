import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows

MAPS, SIZE, PASSES = 30, 8, 100
GROUPS = 7


def _match_perm(Wm, W0):
    """Greedy one-to-one matching: for each map-0 node, the nearest unused map-m prototype."""
    D = np.ascontiguousarray(dist(Wm, W0, True).T)
    n, m = len(W0), len(Wm)
    perm = np.full(n, -1, dtype=int)
    used = np.zeros(m, bool)
    for idx in np.argsort(D.ravel(), kind='stable'):
        j, i = divmod(int(idx), m)
        if perm[j] == -1 and not used[i]:
            perm[j] = i
            used[i] = True
            if np.all(perm >= 0):
                break
    return perm


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ws = [train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES) for i in range(MAPS)]
    Cbar = np.zeros((SIZE * SIZE, SIZE * SIZE))
    perms = []
    for i in range(MAPS):
        C = links(Ztr, Ws[i])
        p = np.arange(SIZE * SIZE) if i == 0 else _match_perm(Ws[i], Ws[0])
        perms.append(p)
        Cbar += C[np.ix_(p, p)]
    Cbar /= MAPS
    U = top_vectors(Cbar + 1e-9, GROUPS)[1]
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    invs = []
    for p in perms:
        inv = np.empty(SIZE * SIZE, dtype=int)
        inv[p] = np.arange(SIZE * SIZE)
        invs.append(inv)

    def assign(Z):
        V = np.zeros((len(Z), GROUPS))
        for i in range(MAPS):
            a = dist(Z, Ws[i]).argmin(1)
            g = lab[invs[i][a]]
            np.add.at(V, (np.arange(len(Z)), g), 1)
        return V.argmax(1)

    return assign(Ztr), assign(Zte)