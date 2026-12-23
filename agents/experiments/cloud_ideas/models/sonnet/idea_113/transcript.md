# Close the weakest cut, open the weakest group

In vote_links, after k-means on S gives 7 training groups, compute for each pair a,b the value mean(S[a,b]) / sqrt(mean(S[a,a]) * mean(S[b,b])) and merge the pair with the highest value. Then for each of the 6 groups with at least 20 rows, cut its submatrix of S in two: take top_vectors(sub, 2), run kmeans on the unit rows with k=2, and compute the normalised cut cut/vol1 + cut/vol2 (volumes and cut taken inside the submatrix). Split the group with the smallest normalised cut, which gives 7 groups again. Place each test row in the final group for which its mean vote T[row, group members] / sqrt(mean(S[group,group])) is largest.

Why: In rqa crawling occupies two groups while cone shuffle run and bench jumping share one although they are separable; moving one group from the first to the second fixes exactly this.

## run_python does it run, what gets merged and split on rqa

```python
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

```

```
script: scripts/step01.py
exit code: 0   time: 3.67 s
--- stdout ---
merged sizes 51 80 ratio 0.07 split sizes 76 55 ncut 0.16 split_is_merged True
merged sizes 48 43 ratio 0.10 split sizes 48 43 ncut 0.18 split_is_merged True
merged sizes 41 50 ratio 0.11 split sizes 41 50 ncut 0.19 split_is_merged True
merged sizes 51 39 ratio 0.12 split sizes 46 27 ncut 0.21 split_is_merged False
merged sizes 43 52 ratio 0.10 split sizes 51 44 ncut 0.20 split_is_merged True
merged sizes 56 76 ratio 0.10 split sizes 76 56 ncut 0.18 split_is_merged True
merged sizes 52 45 ratio 0.10 split sizes 41 56 ncut 0.18 split_is_merged True
merged sizes 79 53 ratio 0.08 split sizes 65 67 ncut 0.18 split_is_merged True
merged sizes 52 79 ratio 0.08 split sizes 76 55 ncut 0.17 split_is_merged True
{'rqa': 0.8101851851851852, 'mean': 0.8101851851851852} 3.5799365043640137

```

## score merge most co-active pair, split the group with smallest normalised cut (as specified)

```python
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

```

```
mean 0.8892, best so far 0.8872 on the same seeds: +0.0020 (standard error 0.0018; children better / worse: 13 / 11)
  rqa       0.8154  (+0.0046)
  autocorr  0.9630  (-0.0006)
time 29.3 s. Score calls left: 2.
```

## Summary

```
Built as specified: merge the pair of groups with the highest normalised co-activity, split the group (of 6, the merged one included) with the smallest normalised cut, place test rows by mean vote. Score +0.0020 (se 0.0018): rqa +0.005, autocorr -0.001, no clear gain. Tested on rqa seed 1: in 8 of 9 folds the group chosen for splitting was the merged one itself, so the step mostly just redraws the same border. Guess: the two halves of crawling are far apart in the vote matrix, so they are never the most co-active pair and the weakest real joint is not the one opened.
```

