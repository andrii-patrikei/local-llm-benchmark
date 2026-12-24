# Remove common movement axis

After np.clip, estimate a common direction from the training rows. Let A=Ztr-Ztr.mean(0), cov=A.T@A/len(Ztr), and v be the eigenvector of the largest eigenvalue of cov. For each row subtract 0.5 times its projection on v: Ztr2=Ztr-0.5*np.outer(Ztr@v,v). Apply the same subtraction to Zte with the same v, then call vote_links(Ztr2,Zte2,seed,maps=20,size=7,passes=200).

Why: A shared axis across all 27 rqa values is likely common drive or sensor coupling rather than task identity. Taking segments relative to that reference direction leaves task-specific differences and may prevent one nuisance direction from splitting crawling.

## run_python Inspect movement_lab and vote_links source

```python
import numpy as np
import movement_lab as ml
print(ml.SETS)
X,y,ch = ml.load("rqa")
print(X.shape, np.unique(y, return_counts=True))
print(ml.__file__)
import inspect
print(inspect.getsource(ml.vote_links))

```

```
script: scripts/step01.py
exit code: 0   time: 0.06 s
--- stdout ---
('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')
(432, 27) (array([1, 2, 3, 4, 5, 6, 7], dtype=int8), array([ 54, 108,  54,  54,  54,  54,  54]))
~/LLMs/local-llm-benchmark/agents/runs/idea_race/qwen4_35b_a3b_thinking/idea_124/movement_lab.py
def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


```

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

## run_python Time and check axis-removal variant on rqa seed 1

```python
import numpy as np, time
import movement_lab as ml

def make(alpha):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
        A = Ztr - Ztr.mean(0)
        cov = A.T @ A / len(Ztr)
        w, V = np.linalg.eigh(cov)
        v = V[:, -1]
        Ztr2 = Ztr - alpha*np.outer(Ztr@v, v)
        Zte2 = Zte - alpha*np.outer(Zte@v, v)
        return ml.vote_links(Ztr2, Zte2, seed, maps=20, size=7, passes=200)
    return cluster

t=time.time()
r = ml.score(make(0.5), sets=("rqa",), seeds=(1,))
print(r, time.time()-t)

```

```
script: scripts/step02.py
exit code: 0   time: 1.39 s
--- stdout ---
{'rqa': 0.8541666666666666, 'mean': 0.8541666666666666} 1.3225018978118896

```

## run_python Compare baseline and alpha sweep on rqa+autocorr, three seeds

```python
import numpy as np, time
import movement_lab as ml
from best import cluster as best

def make(alpha):
    def cluster(Ztr, Zte, seed):
        Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
        A = Ztr - Ztr.mean(0)
        cov = A.T @ A / len(Ztr)
        w, V = np.linalg.eigh(cov)
        v = V[:, -1]
        Ztr2 = Ztr - alpha*np.outer(Ztr@v, v)
        Zte2 = Zte - alpha*np.outer(Zte@v, v)
        return ml.vote_links(Ztr2, Zte2, seed, maps=20, size=7, passes=200)
    return cluster

print("best:", ml.score(best, sets=("rqa","autocorr"), seeds=(0,1,2)))
for a in (0.25,0.5,0.75,1.0):
    t=time.time(); print(a, ml.score(make(a), sets=("rqa","autocorr"), seeds=(0,1,2)), round(time.time()-t,1))

```

```
script: scripts/step03.py
exit code: 0   time: 35.18 s
--- stdout ---
best: {'rqa': 0.8032407407407407, 'autocorr': 0.9637345679012346, 'mean': 0.8834876543209876}
0.25 {'rqa': 0.8040123456790124, 'autocorr': 0.9768518518518519, 'mean': 0.8904320987654322} 6.7
0.5 {'rqa': 0.8472222222222222, 'autocorr': 0.9845679012345679, 'mean': 0.9158950617283951} 6.7
0.75 {'rqa': 0.8850308641975309, 'autocorr': 0.9467592592592593, 'mean': 0.9158950617283951} 8.2
1.0 {'rqa': 0.7862654320987654, 'autocorr': 0.8996913580246914, 'mean': 0.8429783950617284} 6.8

```

## score Remove half of the projection on the top covariance direction before voting maps

```python
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    A = Ztr - Ztr.mean(0)
    cov = A.T @ A / len(Ztr)
    w, V = np.linalg.eigh(cov)
    v = V[:, -1]                      # common direction of the training rows
    Ztr = Ztr - 0.5 * np.outer(Ztr @ v, v)
    Zte = Zte - 0.5 * np.outer(Zte @ v, v)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)

```

```
mean 0.9187, best so far 0.8872 on the same seeds: +0.0315 (standard error 0.0054; children better / worse: 41 / 7)
  rqa       0.8524  (+0.0417)
  autocorr  0.9850  (+0.0214)
time 2.2 s. Score calls left: 2.
```

## run_python Check candidate vs best on all five sets with fresh seeds

```python
import numpy as np, time
from movement_lab import SETS, score
import importlib.util
spec = importlib.util.spec_from_file_location("cand","best.py")
# build candidate inline
from movement_lab import vote_links
def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr,-2,2), np.clip(Zte,-2,2)
    A = Ztr - Ztr.mean(0); cov = A.T@A/len(Ztr)
    w,V = np.linalg.eigh(cov); v = V[:,-1]
    Ztr = Ztr - 0.5*np.outer(Ztr@v,v); Zte = Zte - 0.5*np.outer(Zte@v,v)
    return vote_links(Ztr,Zte,seed,maps=20,size=7,passes=200)
from best import cluster as best
t=time.time()
print("cand fresh seeds:", score(cluster, sets=SETS, seeds=(3,4,5)), round(time.time()-t,1))
print("best fresh seeds:", score(best, sets=SETS, seeds=(3,4,5)), round(time.time()-t,1))

```

```
script: scripts/step04.py
exit code: 0   time: 32.94 s
--- stdout ---
cand fresh seeds: {'rqa': 0.8479938271604939, 'autocorr': 0.9837962962962963, 'spectr': 0.9938271604938271, 'mix': 0.9899691358024691, 'tsfresh': 0.9930555555555556, 'mean': 0.9617283950617284} 16.4
best fresh seeds: {'rqa': 0.8109567901234568, 'autocorr': 0.9637345679012346, 'spectr': 0.9953703703703703, 'mix': 0.9953703703703703, 'tsfresh': 0.9969135802469136, 'mean': 0.9524691358024692} 32.9

```

## finish 

```
Done.
```

## Summary

Built the "remove common movement axis" variant of best.py: after clipping to [-2,2], estimate the top eigenvector v of the training covariance (A = Ztr - Ztr.mean(0), cov = A.T@A/n), then subtract 0.5 * (Ztr@v) outer v from the training rows and the same from the test rows (same v), and hand the result to vote_links(maps=20, size=7, passes=200).

Fixed scorer: mean 0.9187 vs best 0.8872 (+0.0315), rqa 0.8524 (+0.0417), autocorr 0.9850 (+0.0214); 41 children better, 7 worse. Locally on fresh seeds (3,4,5) across all five sets the gain holds: rqa 0.848 vs 0.811, autocorr 0.984 vs 0.964, with only negligible losses on spectr/mix/tsfresh (-0.002 to -0.004). A local alpha sweep (0.25/0.5/0.75/1.0) showed 0.5 is near the top and the effect is not a knife-edge; 1.0 clearly hurts.

Most likely reason: one shared direction across all 27 rqa values carries common drive / sensor coupling and child-independent nuisance rather than task identity; removing half of each row's projection on it leaves the task-specific part of the pattern, so the voting maps stop splitting crawling along that nuisance axis. The small drops on the already-saturated sets (guess: the shared direction there is mildly informative, so subtracting it removes a little signal) are within noise.
