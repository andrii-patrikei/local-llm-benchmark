import numpy as np
from movement_lab import vote_links


def mi_weights(Z, nbins=8, k=10):
    """Average mutual information of each feature with the top-10 PCs,
    by quantile binning; weights normalized to sum to 27."""
    Zc = Z - Z.mean(0)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Zc @ Vt[:k].T
    n, d = Z.shape
    edges = [np.quantile(Z[:, j], np.linspace(0, 1, nbins + 1)) for j in range(d)]
    pedges = [np.quantile(P[:, p], np.linspace(0, 1, nbins + 1)) for p in range(k)]
    fb = [np.clip(np.searchsorted(e, Z[:, j], side='right') - 1, 0, nbins - 1)
          for j, e in enumerate(edges)]
    pb = [np.clip(np.searchsorted(e, P[:, p], side='right') - 1, 0, nbins - 1)
          for p, e in enumerate(pedges)]
    w = np.zeros(d)
    for j in range(d):
        tot = 0.0
        for p in range(k):
            joint = np.zeros((nbins, nbins))
            np.add.at(joint, (fb[j], pb[p]), 1)
            pj = joint.sum(1) / n
            pp = joint.sum(0) / n
            outer = np.outer(pj, pp)
            nz = (joint > 0) & (outer > 0)
            tot += (joint[nz] * np.log(joint[nz] / (n * outer[nz]))).sum() / n
        w[j] = tot / k
    return np.sqrt(w / w.sum() * d)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    w = mi_weights(Ztr)
    Ztr, Zte = Ztr * w, Zte * w
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)