import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    mu = Ztr.mean(0)
    A = Ztr - mu
    B = Zte - mu
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    S = B @ A.T
    out = np.empty(len(B), int)
    for i in range(len(B)):
        idx = np.argsort(-S[i], kind='stable')[:10]
        w = 1.0 / np.maximum(1.0 - S[i, idx], 1e-9)
        out[i] = np.bincount(gtr[idx], weights=w, minlength=7).argmax()
    return gtr, out