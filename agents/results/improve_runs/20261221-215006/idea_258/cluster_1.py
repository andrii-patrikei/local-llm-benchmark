import numpy as np
from movement_lab import vote_links, spectral_7, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr1, gte1 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr2, gte2 = spectral_7(Ztr, Zte, seed)
    C = 0.5 * (gtr1[:, None] == gtr1[None, :]) + 0.5 * (gtr2[:, None] == gtr2[None, :])
    lab, _ = kmeans(unit_rows(top_vectors(C, 7)[1]), 7, seed)
    T = 0.5 * ((gte1[:, None] == gtr1[None, :]) + (gte2[:, None] == gtr2[None, :])).astype(float)
    G = np.zeros((len(lab), 7))
    G[np.arange(len(lab)), lab] = 1
    return lab, (T @ G).argmax(1)