import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    n, k = len(Ztr), 7
    big = int(np.bincount(gtr, minlength=k).argmax())
    small = n // 8 if n % 8 == 0 else n // 7
    caps = np.full(k, small)
    caps[big] = n - 6 * small

    def medoids(lab):
        med = np.zeros((k, Ztr.shape[1]))
        for g in range(k):
            rows = np.where(lab == g)[0]
            if len(rows) == 0:
                med[g] = Ztr.mean(0)
            else:
                A = Ztr[rows]
                d = np.abs(A[:, None] - A[None, :]).sum(2).sum(1)
                med[g] = A[d.argmin()]
        return med

    def balance(D, lab):
        cnt = np.bincount(lab, minlength=k).astype(int)
        while True:
            over = np.where(cnt > caps)[0]
            if len(over) == 0:
                return lab
            avail = np.where(cnt < caps)[0]
            rows = np.where(np.isin(lab, over))[0]
            C = D[np.ix_(rows, avail)] - D[rows, lab[rows]][:, None]
            i, h = np.unravel_index(int(np.argmin(C)), C.shape)
            old = lab[rows[i]]
            lab[rows[i]] = avail[h]
            cnt[old] -= 1
            cnt[avail[h]] += 1

    lab = gtr.copy()
    prev_lab = None
    for _ in range(6):
        med = medoids(lab)
        D = np.abs(Ztr[:, None, :] - med[None]).sum(2)
        lab = balance(D, D.argmin(1))
        if prev_lab is not None and np.array_equal(lab, prev_lab):
            break
        prev_lab = lab.copy()
    med = medoids(lab)
    gte = np.abs(Zte[:, None, :] - med[None]).sum(2).argmin(1)
    return lab, gte