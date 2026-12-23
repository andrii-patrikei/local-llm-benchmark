import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, _ = kmeans(unit_rows(U), 7, seed)
    lab = merge_split(S, lab, seed)
    score = np.full((len(Zte), 7), -np.inf)
    for g in range(7):
        m = lab == g
        if m.any():
            score[:, g] = T[:, m].mean(1) / np.sqrt(max(S[np.ix_(m, m)].mean(), 1e-12))
    return lab, score.argmax(1)


def merge_split(S, lab, seed):
    groups = [np.flatnonzero(lab == g) for g in range(7)]
    groups = [g for g in groups if len(g)]
    if len(groups) < 7:
        return lab
    within = [S[np.ix_(g, g)].mean() for g in groups]
    best = max((S[np.ix_(groups[a], groups[b])].mean() / np.sqrt(within[a] * within[b]), a, b)
               for a in range(7) for b in range(a + 1, 7))
    _, a, b = best
    merged = np.concatenate([groups[a], groups[b]])
    rest = [g for i, g in enumerate(groups) if i not in (a, b)] + [merged]
    cand = []
    for k, g in enumerate(rest):
        if len(g) < 20:
            continue
        sub = S[np.ix_(g, g)]
        _, U, _ = top_vectors(sub, 2)
        two, _ = kmeans(unit_rows(U), 2, seed)
        x, y = two == 0, two == 1
        if not x.any() or not y.any():
            continue
        cut = sub[np.ix_(x, y)].sum()
        cand.append((cut / sub[x].sum() + cut / sub[y].sum(), k, g[x], g[y]))
    if not cand:
        return lab
    ncut, k, x, y = min(cand, key=lambda c: c[0])
    if __name__ == "__main__":
        print("merged sizes", len(groups[a]), len(groups[b]), "ratio %.2f" % best[0],
              "split sizes", len(x), len(y), "ncut %.2f" % ncut, "split_is_merged", k == len(rest) - 1)
    final = [g for i, g in enumerate(rest) if i != k] + [x, y]
    out = np.zeros(len(lab), int)
    for i, g in enumerate(final):
        out[g] = i
    return out


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
