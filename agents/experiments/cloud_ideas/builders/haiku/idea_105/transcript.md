# Cut fourteen groups, then merge to seven

In vote_links take the 14 leading vectors of S instead of 7 and let kmeans cut 14 small groups on unit_rows(U); new rows go to the nearest of the 14 centres exactly as now. Then merge small groups until 7 are left, each time the pair (a, b) with the lowest cost n_a*n_b/(n_a+n_b) * (m_a-m_b)' inv(C_ab) (m_a-m_b), where m_a and m_b are the group means of the 27 clipped features of the training rows. C_ab is the scatter inside the pair itself, steadied by the scatter inside all groups: C_ab = (S_a + S_b + 50*P) / (n_a + n_b + 50), with S_a the sum of squares and products of group a around its mean and P the pooled covariance inside all current groups plus 10% of its mean diagonal on the diagonal. After every merge compute n, m, S and P again; training rows and new rows take the number of the merged group in which their small group ends up.

Why: The cut through crawling goes through one broad cloud, so its halves lie close together in units of their own scatter, while cone shuffle run and bench jumping can be told apart in 96% of the cases by a weighted sum of features, which is what this cost measures. So the halves of crawling should be joined before the two tasks are.

## read_file movement_lab.py

```
(14432 characters)
```

## run_python Smoke test: runs on rqa, seed 1, check time and 7 groups

```python
import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans

K_SMALL = 14
G_FINAL = 7


def _vote(Ztr, Zte, seed, maps=20, size=7, passes=200, K=K_SMALL):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, te, centres


def _merge(X, lab, G=G_FINAL):
    """Merge small groups (rows of X, clipped features) until G are left. Returns small id -> final id."""
    groups = {g: np.where(lab == g)[0] for g in np.unique(lab)}
    members = {g: [g] for g in groups}
    p = X.shape[1]
    while len(groups) > G:
        N = sum(len(r) for r in groups.values())
        means, Ss = {}, {}
        for g, r in groups.items():
            Xg = X[r]
            m = Xg.mean(0)
            D = Xg - m
            means[g], Ss[g] = m, D.T @ D
        Pw = sum(Ss.values()) / max(N - len(groups), 1)
        P = Pw + 0.1 * np.mean(np.diag(Pw)) * np.eye(p)
        best = (np.inf, None, None)
        keys = list(groups)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                na, nb = len(groups[a]), len(groups[b])
                Cab = (Ss[a] + Ss[b] + 50 * P) / (na + nb + 50)
                dm = means[a] - means[b]
                c = na * nb / (na + nb) * dm @ np.linalg.solve(Cab, dm)
                if c < best[0]:
                    best = (c, a, b)
        _, a, b = best
        groups[a] = np.concatenate([groups[a], groups.pop(b)])
        members[a] += members.pop(b)
    out = {}
    for k, ms in enumerate(members.values()):
        for m in ms:
            out[m] = k
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, te, centres = _vote(Ztr, Zte, seed)
    mp = _merge(Ztr, lab)
    present = np.array(sorted(mp))
    gtr = np.array([mp[l] for l in lab])
    # test rows: a centre with no training row is replaced by the nearest centre that has one
    te_map = {}
    for t in np.unique(te):
        if t in mp:
            te_map[t] = mp[t]
        else:
            near = present[((centres[present] - centres[t]) ** 2).sum(1).argmin()]
            te_map[t] = mp[near]
    gte = np.array([te_map[t] for t in te])
    return gtr, gte

```

```
script: scripts/step01.py
exit code: 0   time: 0.19 s
--- stdout ---

```

## run_python Smoke test: rqa, seed 1, timing and group count

```python
import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans

K_SMALL = 14
G_FINAL = 7


def _vote(Ztr, Zte, seed, maps=20, size=7, passes=200, K=K_SMALL):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, te, centres


def _merge(X, lab, G=G_FINAL):
    """Merge small groups (rows of X, clipped features) until G are left. Returns small id -> final id."""
    groups = {g: np.where(lab == g)[0] for g in np.unique(lab)}
    members = {g: [g] for g in groups}
    p = X.shape[1]
    while len(groups) > G:
        N = sum(len(r) for r in groups.values())
        means, Ss = {}, {}
        for g, r in groups.items():
            Xg = X[r]
            m = Xg.mean(0)
            D = Xg - m
            means[g], Ss[g] = m, D.T @ D
        Pw = sum(Ss.values()) / max(N - len(groups), 1)
        P = Pw + 0.1 * np.mean(np.diag(Pw)) * np.eye(p)
        best = (np.inf, None, None)
        keys = list(groups)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                na, nb = len(groups[a]), len(groups[b])
                Cab = (Ss[a] + Ss[b] + 50 * P) / (na + nb + 50)
                dm = means[a] - means[b]
                c = na * nb / (na + nb) * dm @ np.linalg.solve(Cab, dm)
                if c < best[0]:
                    best = (c, a, b)
        _, a, b = best
        groups[a] = np.concatenate([groups[a], groups.pop(b)])
        members[a] += members.pop(b)
    out = {}
    for k, ms in enumerate(members.values()):
        for m in ms:
            out[m] = k
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, te, centres = _vote(Ztr, Zte, seed)
    mp = _merge(Ztr, lab)
    present = np.array(sorted(mp))
    gtr = np.array([mp[l] for l in lab])
    # test rows: a centre with no training row is replaced by the nearest centre that has one
    te_map = {}
    for t in np.unique(te):
        if t in mp:
            te_map[t] = mp[t]
        else:
            near = present[((centres[present] - centres[t]) ** 2).sum(1).argmin()]
            te_map[t] = mp[near]
    gte = np.array([te_map[t] for t in te])
    return gtr, gte


if __name__ == "__main__":
    import time
    from movement_lab import score
    t0 = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time() - t0, 1))
    Xtr = np.random.default_rng(0).normal(size=(200, 27))
    g1, g2 = cluster(Xtr, Xtr[:20], 1)
    print("groups", sorted(set(g1)), sorted(set(g2)))

```

```
script: scripts/step02.py
exit code: 0   time: 8.79 s
--- stdout ---
{'rqa': 0.8379629629629629, 'mean': 0.8379629629629629} time 8.1
groups [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)] [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]

```

## score Cut 14 groups, merge to 7 by the pair cost

```python
import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans

K_SMALL = 14
G_FINAL = 7


def _vote(Ztr, Zte, seed, maps=20, size=7, passes=200, K=K_SMALL):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, centres = kmeans(unit_rows(U), K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, te, centres


def _merge(X, lab, G=G_FINAL):
    """Merge small groups (rows of X, clipped features) until G are left. Returns small id -> final id."""
    groups = {g: np.where(lab == g)[0] for g in np.unique(lab)}
    members = {g: [g] for g in groups}
    p = X.shape[1]
    while len(groups) > G:
        N = sum(len(r) for r in groups.values())
        means, Ss = {}, {}
        for g, r in groups.items():
            Xg = X[r]
            m = Xg.mean(0)
            D = Xg - m
            means[g], Ss[g] = m, D.T @ D
        Pw = sum(Ss.values()) / max(N - len(groups), 1)
        P = Pw + 0.1 * np.mean(np.diag(Pw)) * np.eye(p)
        best = (np.inf, None, None)
        keys = list(groups)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                na, nb = len(groups[a]), len(groups[b])
                Cab = (Ss[a] + Ss[b] + 50 * P) / (na + nb + 50)
                dm = means[a] - means[b]
                c = na * nb / (na + nb) * dm @ np.linalg.solve(Cab, dm)
                if c < best[0]:
                    best = (c, a, b)
        _, a, b = best
        groups[a] = np.concatenate([groups[a], groups.pop(b)])
        members[a] += members.pop(b)
    out = {}
    for k, ms in enumerate(members.values()):
        for m in ms:
            out[m] = k
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, te, centres = _vote(Ztr, Zte, seed)
    mp = _merge(Ztr, lab)
    present = np.array(sorted(mp))
    gtr = np.array([mp[l] for l in lab])
    # test rows: a centre with no training row is replaced by the nearest centre that has one
    te_map = {}
    for t in np.unique(te):
        if t in mp:
            te_map[t] = mp[t]
        else:
            near = present[((centres[present] - centres[t]) ** 2).sum(1).argmin()]
            te_map[t] = mp[near]
    gte = np.array([te_map[t] for t in te])
    return gtr, gte


if __name__ == "__main__":
    import time
    from movement_lab import score
    t0 = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), "time", round(time.time() - t0, 1))
    Xtr = np.random.default_rng(0).normal(size=(200, 27))
    g1, g2 = cluster(Xtr, Xtr[:20], 1)
    print("groups", sorted(set(g1)), sorted(set(g2)))

```

```
mean 0.8996, best so far 0.8872 on the same seeds: +0.0124 (standard error 0.0037; children better / worse: 34 / 9)
  rqa       0.8449  (+0.0341)
  autocorr  0.9543  (-0.0093)
time 59.5 s. Score calls left: 2.
```

## Summary

```
Built merge14.py: vote_links cut into 14 kmeans groups, then merged to 7 by the pair cost n_a*n_b/(n_a+n_b)*(m_a-m_b)'inv(C_ab)(m_a-m_b) with C_ab = (S_a+S_b+50P)/(n_a+n_b+50), P = pooled within-group covariance plus 10% of mean diagonal. Score: mean 0.8996 vs best 0.8872 (+0.0124, SE 0.0037; children better/worse 34/9). rqa +0.034 (0.8449), autocorr -0.009 (0.9543). Most likely reason: the merge joins the halves of the broad crawling cloud before the separable tasks, helping rqa; autocorr loses, which I did not test further (guess). Smoke test on rqa seed 1 ran in 8 s with 7 groups; the 14-group test-row mapping falls back to the nearest non-empty centre if a centre has no training rows (not exercised).
```

