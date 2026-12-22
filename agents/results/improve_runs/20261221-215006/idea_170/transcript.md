# Manhattan→cosine distance for reading

After vote_links produces groups on training data, re-read test assignments: project both Ztr and Zte to unit-length rows (unit_rows), compute cosine distance between test rows and group centroids (mean of unit rows per group from training). Assign each test row to the nearest group by cosine distance. Keep training groups from vote_links unchanged; only test assignment changes.

Why: Manhattan distance on clipped heavy-tailed features may overweight extreme dimensions; cosine distance captures direction of motion patterns and is invariant to magnitude differences that clipping doesn't fully remove.

## read_file best.py

```
import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

```

## run_python Understand data shapes and unit_rows output

```python
import numpy as np
from movement_lab import SETS, load, unit_rows, dist
print("SETS:", SETS)

# Check data shape and one feature set
X, y, child = load("mix")
print("X shape:", X.shape, "y unique:", np.unique(y))

# Quick check: unit_rows and dist behaviour
U = unit_rows(X)
print("U shape:", U.shape, "row norms:", np.linalg.norm(U, axis=1)[:5])
```

```
script: scripts/step01.py
exit code: 0   time: 0.08 s
--- stdout ---
SETS: ('rqa', 'autocorr', 'spectr', 'mix', 'tsfresh')
X shape: (432, 27) y unique: [1 2 3 4 5 6 7]
U shape: (432, 27) row norms: [1. 1. 1. 1. 1.]

```

## run_python Understand vote_links output format

```python
import numpy as np
import inspect
from movement_lab import vote_links

# Check vote_links signature
print(inspect.signature(vote_links))

# Try a quick run to see output format
from movement_lab import load, standardize
X, y, child = load("autocorr")
Ztr, Zte = standardize(X, X)  # just for testing
Ztr_c, Zte_c = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
gtr, gte = vote_links(Ztr_c, Zte_c, seed=1, maps=30, size=8, passes=100)
print("gtr shape:", gtr.shape, "unique:", np.unique(gtr))
print("gte shape:", gte.shape, "unique:", np.unique(gte))
print("gtr sample:", gtr[:20])
print("gte sample:", gte[:20])
```

```
script: scripts/step02.py
exit code: 0   time: 2.33 s
--- stdout ---
(Ztr, Zte, seed, maps=10, size=5, passes=200)
gtr shape: (432,) unique: [0 1 2 3 4 5 6]
gte shape: (432,) unique: [0 1 2 3 4 5 6]
gtr sample: [1 6 4 0 2 5 3 6 4 4 4 5 2 5 3 0 1 6 4 0]
gte sample: [1 6 4 0 2 5 3 6 4 4 4 5 2 5 3 0 1 6 4 0]

```

## run_python Test cosine reassignment on one set

```python
import numpy as np
from movement_lab import vote_links, unit_rows, load, standardize
import time

def cluster_cosine(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    # Project to unit length
    Utr = unit_rows(Ztr)
    Ute = unit_rows(Zte)
    
    # Compute group centroids (mean of unit rows)
    n_groups = max(gtr) + 1
    centroids = np.zeros((n_groups, Utr.shape[1]))
    for g in range(n_groups):
        mask = gtr == g
        centroids[g] = Utr[mask].mean(axis=0)
        # Renormalize centroid to unit length
        centroids[g] /= np.linalg.norm(centroids[g]) + 1e-10
    
    # Assign each test row to nearest centroid by cosine distance
    # cosine distance = 1 - cosine_similarity = 1 - dot(Ute, centroid)
    # Since both are unit length, this is just 1 - dot product
    sim = Ute @ centroids.T  # (n_test, n_groups)
    gte_new = sim.argmax(axis=1)
    
    return gtr, gte_new

# Test on one feature set
X, y, child = load("autocorr")
Z, _ = standardize(X, X)
Ztr_c = np.clip(Z, -3, 3)

t0 = time.time()
gtr, gte = cluster_cosine(Ztr_c, Ztr_c, seed=1)
print(f"Time: {time.time()-t0:.1f}s")
print("gtr unique:", np.unique(gtr))
print("gte unique:", np.unique(gte))

# Quick accuracy check (same data, so just checking consistency)
from movement_lab import name_groups, hits
gtr_named = name_groups(gtr, y)
print("Train accuracy:", (gtr_named == y).mean())
```

```
script: scripts/step03.py
exit code: 1   time: 2.31 s
--- stdout ---
Time: 2.2s
gtr unique: [0 1 2 3 4 5 6]
gte unique: [0 1 2 3 4 5 6]

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/runs/improve/20261221-215006/idea_170/scripts/step03.py", line 44, in <module>
    print("Train accuracy:", (gtr_named == y).mean())
                              ^^^^^^^^^^^^^^
ValueError: operands could not be broadcast together with shapes (7,) (432,) 

```

## run_python Score cosine method on one set, one seed

```python
import numpy as np
from movement_lab import vote_links, unit_rows, score

def cluster_cosine(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    # Project to unit length
    Utr = unit_rows(Ztr)
    Ute = unit_rows(Zte)
    
    # Compute group centroids (mean of unit rows)
    n_groups = max(gtr.max(), gte.max()) + 1
    centroids = np.zeros((n_groups, Utr.shape[1]))
    for g in range(n_groups):
        mask = gtr == g
        if mask.sum() > 0:
            centroids[g] = Utr[mask].mean(axis=0)
            centroids[g] /= np.linalg.norm(centroids[g]) + 1e-10
    
    # Assign each test row to nearest centroid by cosine similarity
    sim = Ute @ centroids.T  # (n_test, n_groups)
    gte_new = sim.argmax(axis=1)
    
    return gtr, gte_new

# Test with movement_lab.score
result = score(cluster_cosine, sets=("autocorr",), seeds=(1,))
print("Result:", result)
```

```
script: scripts/step04.py
exit code: 0   time: 9.79 s
--- stdout ---
Result: {'autocorr': 0.8587962962962963, 'mean': 0.8587962962962963}

```

## run_python Compare original method on same set/seed

```python
import numpy as np
from movement_lab import vote_links, score

# Original best method
def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

result_best = score(cluster_best, sets=("autocorr",), seeds=(1,))
print("Best (vote_links) on autocorr seed 1:", result_best)
```

```
script: scripts/step05.py
exit code: 0   time: 9.83 s
--- stdout ---
Best (vote_links) on autocorr seed 1: {'autocorr': 0.8981481481481481, 'mean': 0.8981481481481481}

```

## run_python Try cosine k-NN instead of centroid

```python
import numpy as np
from movement_lab import vote_links, unit_rows, score

# Try variant: cosine similarity to all training rows, then vote by group
def cluster_cosine2(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    Utr = unit_rows(Ztr)
    Ute = unit_rows(Zte)
    
    # Cosine similarity between each test row and all training rows
    sim = Ute @ Utr.T  # (n_test, n_train)
    
    # For each test row, find the 5 most similar training rows
    k = min(5, sim.shape[1])
    top_k = np.argsort(sim, axis=1)[:, -k:]
    
    # Vote by group among top-k neighbors
    n_groups = max(gtr.max(), gte.max()) + 1
    gte_new = np.zeros(sim.shape[0], dtype=int)
    for i in range(sim.shape[0]):
        neighbor_groups = gtr[top_k[i]]
        # Count votes
        counts = np.bincount(neighbor_groups, minlength=n_groups)
        gte_new[i] = counts.argmax()
    
    return gtr, gte_new

result = score(cluster_cosine2, sets=("autocorr",), seeds=(1,))
print("Cosine k-NN variant on autocorr seed 1:", result)
```

```
script: scripts/step06.py
exit code: 0   time: 9.92 s
--- stdout ---
Cosine k-NN variant on autocorr seed 1: {'autocorr': 0.8819444444444444, 'mean': 0.8819444444444444}

```

## run_python Try cosine with normalized centroids from original space

```python
import numpy as np
from movement_lab import vote_links, unit_rows, score

# Try variant: normalize centroids, but use original space for centroids
def cluster_cosine3(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    # Compute centroids in original clipped space
    n_groups = max(gtr.max(), gte.max()) + 1
    centroids = np.zeros((n_groups, Ztr.shape[1]))
    for g in range(n_groups):
        mask = gtr == g
        if mask.sum() > 0:
            centroids[g] = Ztr[mask].mean(axis=0)
    
    # Normalize test rows and centroids for cosine similarity
    Ute = unit_rows(Zte)
    centroids_norm = unit_rows(centroids)
    
    # Cosine similarity
    sim = Ute @ centroids_norm.T
    gte_new = sim.argmax(axis=1)
    
    return gtr, gte_new

result = score(cluster_cosine3, sets=("autocorr",), seeds=(1,))
print("Cosine with normalized centroids on autocorr seed 1:", result)
```

```
script: scripts/step07.py
exit code: 0   time: 10.63 s
--- stdout ---
Cosine with normalized centroids on autocorr seed 1: {'autocorr': 0.8564814814814815, 'mean': 0.8564814814814815}

```

## run_python Test idea on two feature sets

```python
import numpy as np
from movement_lab import vote_links, unit_rows, score

# Implement the idea exactly as described
def cluster_idea(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    
    # Get training groups from vote_links
    gtr, gte_original = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    # Project both to unit-length rows
    Utr = unit_rows(Ztr)
    Ute = unit_rows(Zte)
    
    # Compute group centroids (mean of unit rows per group from training)
    n_groups = max(gtr.max(), gte_original.max()) + 1
    centroids = np.zeros((n_groups, Utr.shape[1]))
    for g in range(n_groups):
        mask = gtr == g
        if mask.sum() > 0:
            centroids[g] = Utr[mask].mean(axis=0)
            # Normalize centroid to unit length
            norm = np.linalg.norm(centroids[g])
            if norm > 1e-10:
                centroids[g] /= norm
    
    # Compute cosine distance (1 - cosine_similarity) for each test row to each centroid
    # Since both are unit length, cosine_distance = 1 - dot_product
    cosine_sim = Ute @ centroids.T  # (n_test, n_groups)
    
    # Assign each test row to nearest group (highest cosine similarity)
    gte_new = cosine_sim.argmax(axis=1)
    
    return gtr, gte_new

# Test on all 5 sets with 1 seed to see overall performance
result = score(cluster_idea, sets=("autocorr", "rqa"), seeds=(1,))
print("Idea on autocorr and rqa, seed 1:", result)
```

```
script: scripts/step08.py
exit code: 0   time: 16.36 s
--- stdout ---
Idea on autocorr and rqa, seed 1: {'autocorr': 0.8587962962962963, 'rqa': 0.5810185185185185, 'mean': 0.7199074074074074}

```

## run_python Compare original on same two sets

```python
import numpy as np
from movement_lab import vote_links, score

def cluster_best(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)

result = score(cluster_best, sets=("autocorr", "rqa"), seeds=(1,))
print("Best on autocorr and rqa, seed 1:", result)
```

```
script: scripts/step09.py
exit code: 0   time: 16.76 s
--- stdout ---
Best on autocorr and rqa, seed 1: {'autocorr': 0.8981481481481481, 'rqa': 0.6319444444444444, 'mean': 0.7650462962962963}

```

## run_python Get full score on all 5 sets, 3 seeds

```python
import numpy as np
from movement_lab import vote_links, unit_rows, score

def cluster_idea(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte_original = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    Utr = unit_rows(Ztr)
    Ute = unit_rows(Zte)
    
    n_groups = max(gtr.max(), gte_original.max()) + 1
    centroids = np.zeros((n_groups, Utr.shape[1]))
    for g in range(n_groups):
        mask = gtr == g
        if mask.sum() > 0:
            centroids[g] = Utr[mask].mean(axis=0)
            norm = np.linalg.norm(centroids[g])
            if norm > 1e-10:
                centroids[g] /= norm
    
    cosine_sim = Ute @ centroids.T
    gte_new = cosine_sim.argmax(axis=1)
    
    return gtr, gte_new

# Get full score on all 5 sets, 3 seeds
result = score(cluster_idea, sets=("autocorr", "rqa", "spectr", "mix", "tsfresh"), seeds=(0,1,2))
print("Idea full score:", result)
```

```
script: scripts/step10.py
exit code: None   time: 120.11 s
--- stdout ---

--- stderr ---
TIMEOUT: stopped after 120 s
```

## score Cosine distance for test reassignment after vote_links

```python
import numpy as np
from movement_lab import vote_links, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte_original = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    
    Utr = unit_rows(Ztr)
    Ute = unit_rows(Zte)
    
    n_groups = max(gtr.max(), gte_original.max()) + 1
    centroids = np.zeros((n_groups, Utr.shape[1]))
    for g in range(n_groups):
        mask = gtr == g
        if mask.sum() > 0:
            centroids[g] = Utr[mask].mean(axis=0)
            norm = np.linalg.norm(centroids[g])
            if norm > 1e-10:
                centroids[g] /= norm
    
    cosine_sim = Ute @ centroids.T
    gte_new = cosine_sim.argmax(axis=1)
    
    return gtr, gte_new
```

```
mean 0.8586, best so far 0.8944 on the same seeds: -0.0359 (standard error 0.0063; children better / worse: 8 / 43)
  rqa       0.5833  (-0.0544)
  autocorr  0.8611  (-0.0451)
  spectr    0.9641  (-0.0174)
  mix       0.9444  (-0.0336)
  tsfresh   0.9398  (-0.0289)
time 40.3 s. Score calls left: 2.
```

## finish 

```
Done.
```

## Summary

Built a method that replaces vote_links' test assignment with cosine distance to group centroids (computed from unit-length rows). The idea was that cosine distance would handle heavy-tailed features better than Manhattan distance on clipped values.

Result: clearly worse. Mean accuracy 0.8586 vs best 0.8944, a drop of 0.0359 (standard error 0.0063). Every feature set degraded: rqa -0.054, autocorr -0.045, spectr -0.017, mix -0.034, tsfresh -0.029. Children were better in only 8 of 51 cases.

Most likely reason: cosine distance to a single centroid per group discards the rich structural information that vote_links provides through its ensemble of maps, lattice topology, and multi-map voting. The assumption that magnitude differences in clipped heavy-tailed features are noise appears wrong—task patterns likely differ in magnitude as well as direction, so cosine's invariance to magnitude loses useful signal. Additionally, reducing each cluster to a single centroid ignores the local structure and non-convex shape of the groups in 27-dimensional space.
