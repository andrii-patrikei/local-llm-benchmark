import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    k = 12
    D = dist(Ztr, Ztr, manhattan=True)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1)[:, :k]
    m_tr = Ztr[idx].mean(axis=1)
    A_tr = np.concatenate([Ztr, Ztr - m_tr, m_tr], axis=1)
    Dt = dist(Zte, Ztr, manhattan=True)
    idt = np.argsort(Dt, axis=1)[:, :k]
    m_te = Ztr[idt].mean(axis=1)
    A_te = np.concatenate([Zte, Zte - m_te, m_te], axis=1)
    mu = A_tr.mean(axis=0)
    sd = A_tr.std(axis=0)
    sd[sd == 0] = 1.0
    A_tr = np.clip((A_tr - mu) / sd, -2, 2)
    A_te = np.clip((A_te - mu) / sd, -2, 2)
    return vote_links(A_tr, A_te, seed, maps=20, size=7, passes=200)