# Wider clipping range for vote_links

Replace the clip range from (-3,3) to (-2,2) before calling vote_links. This more aggressively truncates extreme features, forcing the Manhattan distances to focus on the dense core of the distribution rather than sparse tails.

Why: The current 3-sd clip still allows substantial tail influence on Manhattan distances; tightening to 2-sd should sharpen the link matrices by reducing outlier-driven winner assignments that add noise to the voting.

## run_python check cluster(-2,2) runs, timing, group count on autocorr

```python
import time
import numpy as np
from movement_lab import load, standardize, folds, score

def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    from movement_lab import vote_links
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

X, y, child = load("autocorr")
f = folds(child, 1)
tr, te = f[0], f[1]
t0 = time.time()
gtr, gte = cluster(X[tr], X[te], 1)
print("time", round(time.time()-t0,1))
print("groups tr:", sorted(set(gtr.tolist())))
print("groups te:", sorted(set(gte.tolist())))
print("accuracy:", (y[te]==np.array(gte).take(0) if False else "n/a"))
```

```
script: scripts/step01.py
exit code: 0   time: 0.46 s
--- stdout ---
time 0.4
groups tr: [0, 1, 2, 3, 4, 5, 6]
groups te: [0, 1, 2, 3, 4, 5]
accuracy: n/a

```

## score clip range tightened from (-3,3) to (-2,2) before vote_links

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
```

```
mean 0.8993, best so far 0.8944 on the same seeds: +0.0049 (standard error 0.0022; children better / worse: 21 / 11)
  rqa       0.6551  (+0.0174)
  autocorr  0.9062  (+0.0000)
  spectr    0.9850  (+0.0035)
  mix       0.9815  (+0.0035)
  tsfresh   0.9688  (+0.0000)
time 49.5 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built the proposed idea: clip standardized features to (-2, 2) instead of (-3, 3) before calling vote_links(maps=30, size=8, passes=100). The scored result was mean 0.8993 vs the previous best 0.8944 (+0.0049, SE 0.0022, 21/11 children better), with the largest gain on rqa (+0.0174) and no losses on autocorr/tsfresh. The improvement is small and borderline relative to seed noise, but consistent across sets and children. Most likely reason: the 27 features are heavy-tailed (values up to 16 sd), and truncating at 2 sd removes more tail influence, so Manhattan distances and best-node assignments in the link matrices are driven by the dense core, sharpening the map voting. I did not test intermediate clips like (-2.5, 2.5), so whether 2 is the optimum is a guess.
