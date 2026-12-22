import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    k = 5
    idx = np.argsort(D, axis=1)[:, :k]
    d = np.take_along_axis(D, idx, axis=1)
    w = np.where(d > 0, 1.0 / (d * d), 1.0)   # exact match -> weight 1 ("self-match")
    labels = np.unique(gtr)
    votes = np.zeros((Zte.shape[0], labels.size))
    for j, lab in enumerate(labels):
        votes[:, j] = (w * (gtr[idx] == lab)).sum(axis=1)
    gte = labels[np.argmax(votes, axis=1)]
    return gtr, gte