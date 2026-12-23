# Place new segments by locally scaled neighbours

Keep the training groups lab from the current method and drop its test placing. With the clipped rows, let r(y) be the Manhattan distance of training row y to its 10th nearest other training row, and r(x) the distance of test row x to its 10th nearest training row. For each test row take the 15 training rows with the smallest d(x,y)/sqrt(r(x)*r(y)) and give it the group with the largest sum of exp(-d(x,y)^2/(r(x)*r(y))) among these 15.

Why: Placing through a single winning node is coarse (49 cells), and local scaling stops crowded crawling rows and hub rows from claiming segments of sparser tasks.

## run_python rqa one seed, runtime

```python
import numpy as np
from movement_lab import vote_links, dist, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)[0]
    ry = np.sort(dist(Ztr, Ztr), axis=1)[:, 10]      # column 0 is the row itself
    D = dist(Zte, Ztr)
    rx = np.sort(D, axis=1)[:, 9]
    s = D / np.sqrt(rx[:, None] * ry[None])
    near = np.argsort(s, axis=1, kind="stable")[:, :15]
    te = []
    for i, n in enumerate(near):
        w = np.exp(-s[i, n] ** 2)                    # = exp(-d^2 / (rx ry))
        te.append(np.bincount(lab[n], weights=w, minlength=7).argmax())
    return lab, np.array(te)

if __name__ == "__main__":
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
script: scripts/step01.py
exit code: 0   time: 3.73 s
--- stdout ---
{'rqa': 0.8055555555555556, 'mean': 0.8055555555555556} 3.6332857608795166

```

## score test rows placed by 15 locally scaled neighbours

```python
import numpy as np
from movement_lab import vote_links, dist, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)[0]
    ry = np.sort(dist(Ztr, Ztr), axis=1)[:, 10]      # column 0 is the row itself
    D = dist(Zte, Ztr)
    rx = np.sort(D, axis=1)[:, 9]
    s = D / np.sqrt(rx[:, None] * ry[None])
    near = np.argsort(s, axis=1, kind="stable")[:, :15]
    te = []
    for i, n in enumerate(near):
        w = np.exp(-s[i, n] ** 2)                    # = exp(-d^2 / (rx ry))
        te.append(np.bincount(lab[n], weights=w, minlength=7).argmax())
    return lab, np.array(te)

if __name__ == "__main__":
    import time
    t = time.time()
    print(score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)

```

```
mean 0.8851, best so far 0.8872 on the same seeds: -0.0020 (standard error 0.0030; children better / worse: 7 / 11)
  rqa       0.8050  (-0.0058)
  autocorr  0.9653  (+0.0017)
time 30.1 s. Score calls left: 2.
```

## Summary

```
Built as written: training groups unchanged, test rows placed by a weighted vote of 15 locally scaled nearest training rows. Score: mean -0.0020 (se 0.0030), rqa -0.006, autocorr +0.002; no gain. Guess: the raw neighbourhoods in rqa mix tasks more than the 20-map vote does, and errors come from the training groups more than from placing.
```

