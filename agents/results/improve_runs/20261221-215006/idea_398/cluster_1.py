import numpy as np
from itertools import permutations
from movement_lab import vote_links, spectral_7, top_vectors, unit_rows, kmeans, GROUPS


def _align(gv, st):
    """conv[spectral label] -> map-ensemble label, by training-row overlap."""
    conv = np.arange(GROUPS)
    A, B = np.unique(gv), np.unique(st)
    if len(A) == 0 or len(B) == 0:
        return conv
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            M[i, j] = np.count_nonzero((gv == a) & (st == b))
    if len(A) == len(B):
        best, bestp = -1.0, tuple(range(len(B)))
        for p in permutations(range(len(B))):
            s = sum(M[i, p[i]] for i in range(len(A)))
            if s > best:
                best, bestp = s, p
        for j, b in enumerate(B):
            conv[b] = A[bestp[j]]
    else:
        for j, b in enumerate(B):
            conv[b] = A[int(M[:, j].argmax())]
    return conv


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gv, gt = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    st, se = spectral_7(Ztr, Zte, seed)
    conv = _align(gv, st)
    allv = np.concatenate([gv, gt])
    alla = np.concatenate([conv[st], conv[se]])
    S = 0.75 * (allv[:, None] == allv[None, :]) + 0.25 * (alla[:, None] == alla[None, :])
    n = len(Ztr)
    w, U, d = top_vectors(S[:n, :n] + 1e-9, GROUPS)
    gtr = kmeans(unit_rows(U), GROUPS, seed)[0]
    T = S[n:, :n]
    scores = np.zeros((len(Zte), GROUPS))
    for g in range(GROUPS):
        m = gtr == g
        if m.any():
            scores[:, g] = T[:, m].mean(1)
    return gtr, scores.argmax(1)