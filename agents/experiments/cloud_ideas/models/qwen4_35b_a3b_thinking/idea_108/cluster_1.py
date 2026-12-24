import numpy as np
from movement_lab import vote_links


def diffuse(Ztr, Zte):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    def pdist(A, B):
        a2 = (A*A).sum(1)[:, None]; b2 = (B*B).sum(1)[None, :]
        d2 = a2 + b2 - 2.0 * A @ B.T
        np.maximum(d2, 0, out=d2)
        return np.sqrt(d2)
    Dtr = pdist(Ztr, Ztr)
    n = Ztr.shape[0]
    idx = np.argpartition(Dtr, 5, axis=1)[:, :6]
    sigma = np.median(Dtr[np.arange(n)[:, None], idx].max(1))
    Ktr = np.exp(-Dtr**2 / (2*sigma**2))
    np.fill_diagonal(Ktr, 0.0)
    Ktr /= Ktr.sum(1, keepdims=True)
    Ztr_s = 0.5*Ztr + 0.5*(Ktr @ Ztr)
    Kte = np.exp(-pdist(Zte, Ztr)**2 / (2*sigma**2))
    Kte /= Kte.sum(1, keepdims=True)
    Zte_s = 0.5*Zte + 0.5*(Kte @ Ztr_s)
    return Ztr_s, Zte_s


def cluster(Ztr, Zte, seed):
    Ztr_s, Zte_s = diffuse(Ztr, Zte)
    return vote_links(Ztr_s, Zte_s, seed, maps=20, size=7, passes=200)
