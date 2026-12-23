"""The groups of the maps are replayed into a linear discriminant.

First system (as before): 20 short maps vote, 28 small groups are cut out of the votes and
merged to seven. Second system (new): a linear rule with one common covariance learns these
groups, gives every training row the group with the best score, learns again from the new
groups, and so on until nothing changes. New rows are placed by this rule."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20


def votes(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """S: how much the maps link two training rows, T: a new row and a training row."""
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


def cut(S, T, seed, k=SMALL, vectors=VECTORS):
    """k groups of the training rows by spectral clustering, new rows go to the nearest centre."""
    w, U, d = top_vectors(S, vectors)
    lab, centres = kmeans(unit_rows(U), k, seed, starts=10)
    used = np.unique(lab)                                             # no empty groups
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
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


def rule(Z, lab, m=None, ridge=0.01, smallest=10):
    """Linear discriminant learned from the groups: (weights, constants, means)."""
    G = lab.max() + 1 if m is None else len(m)
    n = np.bincount(lab, minlength=G)
    new = np.stack([Z[lab == g].mean(0) if n[g] >= smallest or m is None else m[g] for g in range(G)])
    E = Z - new[lab]
    P = E.T @ E / (len(Z) - G)
    P = P + ridge * np.trace(P) / len(P) * np.eye(len(P))
    w = np.linalg.solve(P, new.T)
    return w, np.log(np.maximum(n, 1) / len(Z)) - 0.5 * (new.T * w).sum(0), new


def replay(Z, lab, rounds=20, ridge=0.01):
    """The rule teaches itself: groups -> rule -> groups, until nothing changes."""
    m = None
    for _ in range(rounds):
        w, c, m = rule(Z, lab, m, ridge)
        new = (Z @ w + c).argmax(1)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab, w, c


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    a, _ = cut(*votes(Ztr, Zte, seed), seed)
    lab = merge(Ztr, a)[a]
    A = np.c_[Ztr, np.ones(len(Ztr))]
    B = np.c_[Zte, np.ones(len(Zte))]
    P = 10.0 * np.eye(A.shape[1])
    P[-1, -1] = 0
    H = np.linalg.solve(A.T @ A + P, A.T)
    for _ in range(10):
        M = H @ np.eye(7)[lab]
        lab = (A @ M).argmax(1)
    return lab, (B @ M).argmax(1)
