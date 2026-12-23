"""Two rules teach each other.

Up to the vote of the 28 cuts nothing is new. After it two rules learn together: the Gaussian
mixture (every group has a mean and a scatter) and a kernel rule (every row is named by the
rows around it, ridge regression of the group memberships). Only the training rows on which
both agree teach in the next round, every row is always judged without itself. At the end a
row gets the group with the largest sum of the two votes."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3
OWN, ROUNDS, REACH, RIDGE = 0.25, 12, 1.0, 0.3


def votes(Z, seed, maps=20, size=7, passes=200):
    """How much the maps link two rows."""
    Z = np.ascontiguousarray(Z)
    S = np.zeros((len(Z), len(Z)))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        S += (C / d[:, None] / d)[np.ix_(a, a)] / maps
    return S


def space(S, vectors=VECTORS):
    """The rows in the space of the leading vectors, all with length 1."""
    return unit_rows(top_vectors(S, vectors)[1])


def cut(U, seed, k=SMALL, starts=10):
    """k small groups of the rows."""
    return np.unique(kmeans(U, k, seed, starts=starts)[0], return_inverse=True)[1]     # no empty groups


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


def second_round(Z, seed):
    """Votes of all maps and the rows in units of the scatter inside the groups."""
    S = votes(Z, seed)
    a = cut(space(S), seed)
    A, w = units(Z, merge(Z, a)[a])
    Y = Z @ A
    return S + votes(Y, seed, maps=10) + votes(Y * w, seed, maps=10), Y


def many_cuts(U, Y, seed, runs=RUNS, scales=SCALES, starts=STARTS):
    """Groups of the rows in every run (runs x rows)."""
    small = [cut(U, 1000 * seed + r, scales[r % len(scales)], starts) for r in range(runs)]
    return np.stack([merge(Y, a)[a] for a in small])


def agree(A):
    """One group per row from many runs: names from the run that agrees best with the others,
    then the most frequent group."""
    same = np.stack([(a[:, None] == a).ravel() for a in A]).astype(np.float32)
    alike = same @ same.T + (1 - same) @ (1 - same).T                 # pairs that two runs treat alike
    ref = A[alike.sum(1).argmax()]
    count = np.zeros((len(ref), GROUPS))
    for p in A:
        shared = np.zeros((GROUPS, GROUPS))
        np.add.at(shared, (p, ref), 1)
        count[np.arange(len(p)), shared.argmax(1)[p]] += 1
    return count.argmax(1)


def widths(Y, P, own=OWN):
    """Rows, mean and scatter of every group; P: probabilities of the rows (rows x groups)."""
    n = P.sum(0)
    m = P.T @ Y / n[:, None]
    O = np.stack([(P[:, [g]] * (Y - m[g])).T @ (Y - m[g]) / n[g] for g in range(len(n))])
    return n, m, own * O + (1 - own) * (n[:, None, None] * O).sum(0) / n.sum()


def density(Y, n, m, C, P=None, own=OWN):
    """Log of share times density of every row in every group. With P (Y are the training rows
    and P their probabilities) every row is taken out of the mean and the scatter first."""
    out = np.empty((len(Y), len(n)))
    for g in range(len(n)):
        E = Y - m[g]
        q, size, s = (E @ np.linalg.inv(C[g]) * E).sum(1), np.linalg.slogdet(C[g])[1], n[g]
        if P is not None:
            s = np.maximum(n[g] - P[:, g], 1)
            c = P[:, g] * (own / n[g] + (1 - own) / n.sum())          # weight of the row in the scatter
            c = 1 - np.minimum(c * q, 0.9)
            q, size = (n[g] / s) ** 2 * q / c, size + np.log(c)
        out[:, g] = np.log(s) - 0.5 * size - 0.5 * q
    return out


def soft(L):
    """Probabilities from the logs of share times density."""
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def share(F):
    """Kernel scores cut to 0..1, every row with sum 1."""
    F = np.clip(F, 0, 1)
    return F / np.maximum(F.sum(1, keepdims=True), 1e-9)


def gram(A, B):
    """Kernel between the rows of A and B, in units of the scatter inside the groups."""
    d = (A * A).sum(1)[:, None] + (B * B).sum(1) - 2 * A @ B.T
    return np.exp(-np.maximum(d, 0) / (2 * A.shape[1] * REACH ** 2))


def judge(Z, V, lab, w):
    """Both rules learn from the training rows with w = 1. Votes of the mixture and the kernel
    rule for the training rows Z (each judged without itself) and for the new rows V."""
    G = lab.max() + 1
    M, t = np.eye(G)[lab] * w[:, None], np.flatnonzero(w)
    A = units(Z[t], lab[t])[0]
    Y, B = Z @ A, V @ A
    model = widths(Y, M)
    K = gram(Y[t], Y[t])
    R = np.linalg.inv(K + RIDGE * np.eye(len(t)))
    C = R @ (M[t] - 1 / G)
    F, h = gram(Y, Y[t]) @ C, (K * R).sum(1)[:, None]                 # h: weight of a row in its own score
    F[t] = (F[t] - h * (M[t] - 1 / G)) / (1 - h)
    return soft(density(Y, *model, M)), share(F + 1 / G), soft(density(B, *model)), share(gram(B, Y[t]) @ C + 1 / G)


def together(Z, V, lab, rounds=ROUNDS):
    """The two rules start from the groups lab and learn from the rows on which they agree."""
    G, w = lab.max() + 1, np.ones(len(lab))
    for _ in range(rounds):
        p, k, _, _ = judge(Z, V, lab, w)
        new, both = p.argmax(1), (p.argmax(1) == k.argmax(1)).astype(float)
        same = np.array_equal(new, lab) and np.array_equal(both, w)
        if same or np.bincount(new[both > 0], minlength=G).min() < 5:
            break
        lab, w = new, both
    p, k, q, j = judge(Z, V, lab, w)
    return (p + k).argmax(1), (q + j).argmax(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, Y = second_round(Ztr, seed)
    return together(Ztr, Zte, np.unique(agree(many_cuts(space(S), Y, seed)), return_inverse=True)[1])
