import math
import numpy as np
from movement_lab import vote_links


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def _best(Ztr, Zte, seed):
    A, B = _qnorm(Ztr, Zte, 2.5)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)


def _majority(L):
    """Majority across the 5 aligned label vectors; ties go to block 0 (rqa)."""
    n = L.shape[1]
    k = int(L.max()) + 1
    cnt = np.zeros((k, n), int)
    for b in range(L.shape[0]):
        cnt[L[b], np.arange(n)] += 1
    bonus = (np.arange(k)[:, None] == L[0][None, :]).astype(int)
    return (cnt + bonus).argmax(0)


def cluster(Ztr, Zte, seed):
    if Ztr.shape[1] == 135:
        # five 27-column blocks: rqa, autocorr, spectr, mix, tsfresh
        Ltr, Lte = [], []
        for b in range(5):
            g1, g2 = _best(Ztr[:, 27 * b:27 * (b + 1)], Zte[:, 27 * b:27 * (b + 1)], seed)
            Ltr.append(np.asarray(g1, int))
            Lte.append(np.asarray(g2, int))
        K = max(int(L.max() for L in Ltr + Lte)) + 1
        ref = Ltr[0]                      # rqa block is the reference and tie-breaker
        luts = [np.arange(K)]
        for b in range(1, 5):
            C = np.zeros((K, K))
            np.add.at(C, (ref, Ltr[b]), 1)
            used_i, used_j = set(), set()
            perm = {}
            for f in np.argsort(-C, axis=None):
                i, j = divmod(int(f), K)
                if C[i, j] <= 0:
                    break
                if i in used_i or j in used_j:
                    continue
                perm[j] = i
                used_i.add(i)
                used_j.add(j)
            lut = np.arange(K)
            for j, i in perm.items():
                lut[j] = i
            luts.append(lut)
        atr = np.array([luts[b][Ltr[b]] for b in range(5)])
        ate = np.array([luts[b][Lte[b]] for b in range(5)])
        return _majority(atr), _majority(ate)
    return _best(Ztr, Zte, seed)