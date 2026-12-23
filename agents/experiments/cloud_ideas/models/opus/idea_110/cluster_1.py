"""Every map of the second round has its own units.

The first votes are cut ten times (other starts, 16 to 40 small groups, merged to seven). Each
of these cuts gives its own units, and in the second round map i learns in the units of cut i.
So a mistake of one cut can blind only one map (and its weighted twin) for a direction.
Everything after the votes stays: many cuts vote for seven groups, and a Gaussian mixture in
which every group has a scatter of its own starts from them and places the new rows."""
import numpy as np
from movement_lab import dist, kmeans, links, top_vectors, train_map, unit_rows

GROUPS, SMALL, VECTORS = 7, 28, 20
RUNS, SCALES, STARTS = 28, (16, 20, 24, 28, 32, 36, 40), 3
OWN, ROUNDS, METRICS = 0.25, 15, 10


def vote(Z, seed, size=7, passes=200):
    """How much one map links two rows."""
    Z = np.ascontiguousarray(Z)
    W = train_map(Z, seed, size, passes=passes)
    a = dist(Z, W).argmin(1)
    C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
    d = np.sqrt(np.maximum(C.sum(1), 1))
    return (C / d[:, None] / d)[np.ix_(a, a)]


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


def second_round(Z, seed, maps=20, metrics=METRICS):
    """Votes of all maps (every map of the second round in the units of its own cut), and the
    rows in the units of one more cut, for the merging that follows."""
    S = sum(vote(Z, 1000 * seed + i) for i in range(maps)) / maps
    U = space(S)
    for i in range(metrics):
        a = cut(U, 1000 * seed + i, SCALES[i % len(SCALES)], STARTS)
        A, w = units(Z, merge(Z, a)[a])
        S = S + (vote(Z @ A, 1000 * seed + i) + vote(Z @ A * w, 1000 * seed + i)) / metrics
    a = cut(U, seed)
    return S, Z @ units(Z, merge(Z, a)[a])[0]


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


def mixture(Y, lab, rounds=ROUNDS):
    """The mixture that starts from the groups lab. Returns the groups of the rows and the
    rows, mean and scatter of every group."""
    P = np.eye(lab.max() + 1)[lab]
    for _ in range(rounds):
        L = density(Y, *widths(Y, P), P)
        P = np.exp(L - L.max(1, keepdims=True))
        P = P[:, P.sum(0) > 1]                                        # a group without rows is dropped
        P /= P.sum(1, keepdims=True)
    model = widths(Y, P)
    return density(Y, *model, P).argmax(1), model


def start(Z, seed):
    """The voted groups of the training rows."""
    S, Y = second_round(Z, seed)
    return np.unique(agree(many_cuts(space(S), Y, seed)), return_inverse=True)[1]


def finish(Ztr, Zte, lab):
    """Groups of the training rows and the new rows from the mixture that starts from lab."""
    A = units(Ztr, lab)[0]
    groups, model = mixture(Ztr @ A, lab)
    return groups, density(Zte @ A, *model).argmax(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return finish(Ztr, Zte, start(Ztr, seed))
