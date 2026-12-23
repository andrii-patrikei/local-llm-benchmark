"""Many cuts at several scales vote.

The votes of the maps are the same as before (two rounds, the second one in units of the
scatter inside the groups). New is the end: the cut into small groups and the merging to seven
are repeated 28 times, with 16 to 40 small groups and other starts of k-means. The run that
agrees best with all others gives the names of the groups; every row gets the group that it
received most often."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """S: how much the maps link two training rows, T: a new row and a training row."""
    Ztr, Zte = np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def space(S, T, vectors=VECTORS):
    """Training rows and new rows in the space of the leading vectors, all with length 1."""
    w, U, d = top_vectors(S, vectors)
    return unit_rows(U), unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)


def cut(U, V, seed, k=SMALL, starts=10):
    """k small groups of the training rows, new rows go to the nearest centre."""
    lab, centres = kmeans(U, k, seed, starts=starts)
    used = np.unique(lab)                                             # no empty groups
    return np.searchsorted(used, lab), ((V[:, None] - centres[used][None]) ** 2).sum(2).argmin(1)


def merge(Z, lab, k=GROUPS, ridge=0.1):
    """Joins the cheapest pair of groups of the rows Z until k are left. Returns the final
    group of every small group."""
    G = lab.max() + 1
    member = [[g] for g in range(G)]
    n = np.bincount(lab).astype(float)
    m = np.stack([Z[lab == g].mean(0) for g in range(G)])
    inside = (Z - m[lab]).T @ (Z - m[lab])                            # scatter inside all groups
    while len(n) > k:
        P = inside / (len(Z) - len(n))
        P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
        a, b = np.triu_indices(len(n), 1)
        e, h = m[a] - m[b], n[a] * n[b] / (n[a] + n[b])
        i = (h * (e @ np.linalg.inv(P) * e).sum(1)).argmin()
        a, b, e, h = a[i], b[i], e[i], h[i]
        inside = inside + h * np.outer(e, e)                          # scatter that the merge adds
        m[a], n[a] = (n[a] * m[a] + n[b] * m[b]) / (n[a] + n[b]), n[a] + n[b]
        m, n = np.delete(m, b, 0), np.delete(n, b)
        member[a] += member.pop(b)
    final = np.zeros(G, int)
    for g, small in enumerate(member):
        final[small] = g
    return final


def units(Z, lab, ridge=0.01):
    """(A, w): the columns of Z @ A are directions in units of the scatter inside the groups.
    r is the total scatter of a direction in these units, 1 - 1/r the share of it that lies
    between the groups, w the square root of this share."""
    m = np.stack([Z[lab == g].mean(0) for g in range(lab.max() + 1)])
    P = (Z - m[lab]).T @ (Z - m[lab]) / (len(Z) - len(m))
    v, V = np.linalg.eigh(P + ridge * np.trace(P) / len(P) * np.eye(len(P)))
    H = V / np.sqrt(v)
    r, R = np.linalg.eigh(H.T @ np.cov(Z.T) @ H)
    return H @ R, np.sqrt(np.maximum(0, 1 - 1 / np.maximum(r, 1e-9)))


def many_cuts(U, V, Y, seed, runs=RUNS, scales=SCALES, starts=STARTS):
    """Groups of the training rows and the new rows in every run (runs x rows)."""
    A, B = [], []
    for r in range(runs):
        a, b = cut(U, V, 1000 * seed + r, scales[r % len(scales)], starts)
        final = merge(Y, a)
        A.append(final[a])
        B.append(final[b])
    return np.stack(A), np.stack(B)


def agree(A, B):
    """One group per row from many runs: names from the run that agrees best with the others,
    then the most frequent group."""
    same = np.stack([(a[:, None] == a).ravel() for a in A]).astype(np.float32)
    alike = same @ same.T + (1 - same) @ (1 - same).T                 # pairs that two runs treat alike
    ref = A[alike.sum(1).argmax()]
    a, b = np.zeros((len(ref), GROUPS)), np.zeros((B.shape[1], GROUPS))
    for p, q in zip(A, B):
        shared = np.zeros((GROUPS, GROUPS))
        np.add.at(shared, (p, ref), 1)
        name = shared.argmax(1)
        a[np.arange(len(p)), name[p]] += 1
        b[np.arange(len(q)), name[q]] += 1
    return a.argmax(1), b.argmax(1)


def second_round(Ztr, Zte, seed):
    """Votes of all maps and the training rows in units of the scatter inside the groups."""
    S, T = votes(Ztr, Zte, seed)
    a, _ = cut(*space(S, T), seed)
    A, w = units(Ztr, merge(Ztr, a)[a])
    Ytr, Yte = Ztr @ A, Zte @ A
    for scale in (1.0, w):
        s, t = votes(Ytr * scale, Yte * scale, seed, maps=10)
        S, T = S + s, T + t
    return S, T, Ytr, Yte


def cluster(Ztr, Zte, seed):
    S, T, Y, _ = second_round(np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2), seed)
    return agree(*many_cuts(*space(S, T), Y, seed))
