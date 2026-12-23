# Slow linear learner consolidates the fast groups

Run the current method to get the training groups. Then, on the clipped 27 features plus a constant 1, fit ridge regression (penalty 10, constant not penalised) to the one-hot group matrix of the training rows, and give every training row the group with the largest output; repeat fit and reassign 10 times. The final regression places both the training rows and the new rows (argmax), and these are the returned groups.

Why: A linear rule can separate the rqa tasks far better than now (0.94 with labels), and replaying the rough groups into it smooths away segments that the map put in the wrong group.

## score ridge consolidation of groups, 10 rounds

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, _ = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    A = np.c_[Ztr, np.ones(len(Ztr))]
    B = np.c_[Zte, np.ones(len(Zte))]
    P = 10.0 * np.eye(A.shape[1])
    P[-1, -1] = 0
    H = np.linalg.solve(A.T @ A + P, A.T)
    for _ in range(10):
        M = H @ np.eye(7)[lab]
        lab = (A @ M).argmax(1)
    return lab, (B @ M).argmax(1)

```

```
mean 0.8863, best so far 0.8872 on the same seeds: -0.0009 (standard error 0.0059; children better / worse: 17 / 17)
  rqa       0.8287  (+0.0179)
  autocorr  0.9439  (-0.0197)
time 15.6 s. Score calls left: 2.
```

## Summary

```
Built: ridge (penalty 10) replay of vote_links groups, 10 rounds, final linear model places train and test. Score: mean -0.0009 (rqa +0.018, autocorr -0.020), no gain. Guess: linear rule cleans the noisy rqa groups but moves good autocorr borders towards a linear cut.
```

