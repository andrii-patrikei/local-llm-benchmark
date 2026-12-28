# Agent run 20261228-121948

Role: curious data scientist. Coder: qwen. Prompt: coder_agent_v6.3.md (be0408447af0). Step limit: 12.

## Task

**Hypothesis:** Take finished default maps and train on for 2,000 steps on the 100 flowers that are not setosa, with alpha 0.013 and sigma 1.0 held constant. Own nodes of setosa are nodes that win setosa flowers and no others, judged on all 150 flowers. On a 16x10 grid setosa keeps a larger share of its own nodes than on the 8x5 grid.

**Prediction:** 

## Turn 1  (357 tokens, 2.69 s)

Qwen says: Testing whether larger grids keep setosa own nodes more — first verifying the baseline, then running the two trainings.

**read_file** {"name": "som_lab.py"}

```
"""som_lab: a small, importable SOM toolkit for the agent experiments.

Adapted from code/som_python_v5/som_iris.py (written by the local Qwen model
in the benchmark and reviewed by hand). The maths is unchanged; this version
only turns the fixed constants into parameters so agents can run experiments:
other grid sizes, step counts, decay schedules and seeds.

With the defaults (8 x 5 grid, 10,000 steps, alpha 0.5 -> 0.01,
sigma 3.0 -> 0.5, seed 42) it reproduces the benchmark run exactly:
QE 0.3706, TE 0.0267, 35 / 40 nodes used, purity 0.9667.

Training runs in compiled code when it can (som_core.c, bit for bit the same
weights, about 20 times faster), else in the NumPy loop below.

Quick use:
    from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many
    X, Xz, y = load_iris()
    W, info = train_som(Xz, seed=42)
    print(evaluate(Xz, W, y, rows=8, cols=5))
    m = evaluate_many(Xz, train_many(Xz, seeds=range(200)), y, 8, 5)   # under 1 s
    print(m["qe"].mean(), m["te"].mean())
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import som_core
except ImportError:                      # a lone copy of this file still works
    som_core = None

FEATURES = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- data
def load_iris(path=None):
    """Return (X raw, Xz z-score
```

## Turn 2  (143 tokens, 1.13 s)

**run_python** (baseline check seed 42):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("shapes", Xz.shape, y.shape)
W, info = som_lab.train_som(Xz, seed=42)
print("benchmark", som_lab.evaluate(Xz, W, y, 8, 5))
print(info["W0"].flatten()[:5], info["W0"].flatten()[-5:])

```

```
script: scripts/step01.py
exit code: 0   time: 0.13 s
--- stdout ---
shapes (150, 4) (150,)
benchmark {'qe': 0.37062577071350045, 'te': 0.02666666666666667, 'nodes_used': 35, 'nodes_total': 40, 'purity': 0.9666666666666667}
[-1.87002413 -0.13197948 -1.51073881 -1.44707648  0.79566902] [-1.18381211 -0.29484182 -0.82256978  0.25122143  0.13250973]

```

## Turn 3  (809 tokens, 6.19 s)

**run_python** (baseline + train on 100 non-setosa + paired comparison 8x5 vs 16x10):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
X0, y0 = Xz[:100], y[:100]
X1, y1 = Xz[100:], y[100:]

# baseline: 10000 steps defaults
Ws = som_lab.train_many(Xz, range(10000))
print("Ws shape", Ws.shape)
ev = som_lab.evaluate_many(Xz, Ws, y, 8, 5)
print("baseline 0-9999", ev)
# train on 100 non-setosa, alpha 0.013 constant sigma 1.0, 2000 steps, init=W
Ws2 = som_lab.train_many(X0, range(200), alpha=(0.013, 0.013), sigma=(1.0, 1.0), init="data")
print("W2 shape", Ws2.shape)
ev2 = som_lab.evaluate_many(X0, Ws2, y0, 8, 5)
print("train_on_100", ev2)

# full 150 purity for own nodes
def own_purity(Xz, W):
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    correct = 0
    for node in np.unique(assign):
        _, counts = np.unique(y[assign==node], return_counts=True)
        correct += counts.max()
    return float(correct/len(y))
print("full purity own", own_purity(Xz, Ws), own_purity(X0, Ws2))

# paired comparison same seeds 0-199
Ws3 = som_lab.train_many(X1, range(200), alpha=(0.013, 0.013), sigma=(1.0, 1.0), init="data")
ev3 = som_lab.evaluate_many(X1, Ws3, y1, 16, 10)
print("16x10 paired", ev3)

```

```
script: scripts/step02.py
exit code: 1   time: 7.8 s
--- stdout ---
Ws shape (10000, 40, 4)
baseline 0-9999 {'qe': array([0.37320667, 0.3645324 , 0.37819521, ..., 0.36882376, 0.37571895,
       0.37611768], shape=(10000,)), 'te': array([0.02666667, 0.        , 0.01333333, ..., 0.02      , 0.02666667,
       0.        ], shape=(10000,)), 'nodes_used': array([35, 35, 36, ..., 35, 35, 36], shape=(10000,)), 'nodes_total': array([40, 40, 40, ..., 40, 40, 40], shape=(10000,)), 'purity': array([0.96666667, 0.97333333, 0.96      , ..., 0.96666667, 0.96      ,
       0.94666667], shape=(10000,))}
W2 shape (200, 40, 4)
train_on_100 {'qe': array([0.38421605, 0.36948471, 0.36217576, 0.37365684, 0.38303714,
       0.35935775, 0.38914167, 0.39029516, 0.38024042, 0.36001762,
       0.37806224, 0.36816988, 0.38585132, 0.36916714, 0.35137175,
       0.367139  , 0.38255755, 0.3714306 , 0.38425586, 0.36623924,
       0.37296302, 0.37592396, 0.37111364, 0.35792265, 0.37473228,
       0.35658243, 0.3405554 , 0.39175901, 0.36614506, 0.39215576,
       0.35444532, 0.37755087, 0.39286318, 0.36785646, 0.38342388,
       0.36098486, 0.3866695 , 0.38270307, 0.39972546, 0.38106346,
       0.37918362, 0.36914831, 0.36040528, 0.37626476, 0.36533694,
       0.36499774, 0.35894035, 0.37888119, 0.35787539, 0.35243247,
       0.36788031, 0.39314618, 0.39416003, 0.37023997, 0.37014303,
       0.38354442, 0.37857965, 0.3723865 , 0.37357308, 0.36823213,
       0.37327377, 0.34994722, 0.37204487, 0.36592125, 0.37237609,
       0.37969632, 0.36597755, 0.37115157, 0.40214828, 0.39164944,
       0.35349408, 0.41249461, 0.36545479, 0.37525562, 0.36689007,
       0.38701401, 0.35018
... [3738 characters cut] ...
, 28, 29, 31, 28,
       30, 30, 30, 29, 31, 29, 32, 30, 27, 28, 33, 31, 31, 33, 27, 25, 29,
       32, 27, 34, 27, 31, 30, 28, 28, 25, 31, 29, 32, 33]), 'nodes_total': array([40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40]), 'purity': array([1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  , 1.  , 0.99, 0.99,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 1.  , 0.99, 1.  , 0.99, 1.  , 1.  , 1.  , 1.  , 1.  , 0.99,
       1.  , 0.99, 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 0.99, 1.  ,
       1.  , 1.  , 0.99, 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  , 1.  , 1.  , 1.  , 0.99,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  , 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  , 1.  , 0.99, 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  , 1.  ,
       1.  , 1.  , 1.  , 1.  , 1.  , 0.99, 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 0.99, 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ,
       1.  , 0.99, 1.  , 0.99, 0.99, 1.  , 1.  , 0.99, 1.  , 1.  , 1.  ,
       1.  , 1.  ])}

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-121825_small_lora_20261228-1203/runs/forget_grid_r1/20261228-121948_agent_take-finished-default-maps-and-train-on/scripts/step02.py", line 26, in <module>
    print("full purity own", own_purity(Xz, Ws), own_purity(X0, Ws2))
                             ~~~~~~~~~~^^^^^^^^
  File "~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-121825_small_lora_20261228-1203/runs/forget_grid_r1/20261228-121948_agent_take-finished-default-maps-and-train-on/scripts/step02.py", line 19, in own_purity
    d2 = som_lab.distances(Xz, W)
  File "~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-121825_small_lora_20261228-1203/runs/forget_grid_r1/20261228-121948_agent_take-finished-default-maps-and-train-on/som_lab.py", line 176, in distances
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)
             ~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~
ValueError: operands could not be broadcast together with shapes (150,1,4) (1,10000,40,4) 

```

## Turn 4  (492 tokens, 5.29 s)

**run_python** (debug train_many shape):

```python
import numpy as np, som_lab
Xz = som_lab.Xz
print("Xz", Xz.shape, "y", som_lab.y.shape)
Ws = som_lab.train_many(Xz, range(10000))
print("Ws shape", Ws.shape, "W0", Ws[0][:10, :])
print("Ws[0] shapes", Ws[0].shape)
Ws2 = som_lab.train_many(Xz, range(20000))  # test second call
print("Ws2 shape", Ws2.shape)
print("Ws[0] == Ws2[0]", np.array_equal(Ws[0], Ws2[0]))
print("Ws2 purity", som_lab.evaluate_many(Xz, Ws2, som_lab.y, 8, 5)["purity"].mean())

```

```
script: scripts/step03.py
exit code: 1   time: 0.06 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-121825_small_lora_20261228-1203/runs/forget_grid_r1/20261228-121948_agent_take-finished-default-maps-and-train-on/scripts/step03.py", line 2, in <module>
    Xz = som_lab.Xz
         ^^^^^^^^^^
AttributeError: module 'som_lab' has no attribute 'Xz'

```

## Turn 5  (243 tokens, 1.66 s)

**run_python** (debug train_many shapes and equality):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("shapes", Xz.shape, y.shape)
Ws = som_lab.train_many(Xz, range(10000))
print("Ws shape", Ws.shape, "W0", Ws[0][:10, :])
print("Ws[0] shapes", Ws[0].shape)
Ws2 = som_lab.train_many(Xz, range(20000))
print("Ws2 shape", Ws2.shape)
print("Ws[0] == Ws2[0]", np.array_equal(Ws[0], Ws2[0]))
print("Ws2 purity mean", som_lab.evaluate_many(Xz, Ws2, y, 8, 5)["purity"].mean())

```

```
script: scripts/step04.py
exit code: 0   time: 19.79 s
--- stdout ---
shapes (150, 4) (150,)
Ws shape (10000, 40, 4) W0 [[ 0.6036537  -0.57939644  0.95194896  1.19883969]
 [ 0.77424835 -0.01215099  1.00058323  1.34043759]
 [ 0.86214882  0.4775838   1.05728002  1.44328974]
 [ 1.42843764  0.47406516  1.23401556  1.37781573]
 [ 1.96147563 -0.04806097  1.45542687  1.19406417]
 [ 0.57281187 -0.86778716  0.88038504  0.86846402]
 [ 0.51868954 -0.42013261  0.88085384  0.94860585]
 [ 0.73615199  0.09853159  0.89986434  1.10849311]
 [ 1.27506565  0.11065941  1.01629076  1.12350496]
 [ 1.63374155 -0.08912068  1.18567667  0.89022227]]
Ws[0] shapes (40, 4)
Ws2 shape (20000, 40, 4)
Ws[0] == Ws2[0] True
Ws2 purity mean 0.963169

```

## Turn 6  (166 tokens, 1.53 s)

**run_python** (inspect train_many source):

```python
import inspect, som_lab
print(inspect.getsource(som_lab.train_many)[:2000])

```

```
script: scripts/step05.py
exit code: 0   time: 0.06 s
--- stdout ---
def train_many(Xz, seeds, threads=None, **settings):
    """One map per seed, trained in parallel. settings: the options of train_som.
    Returns the weights as one array of shape (n_seeds, rows*cols, n_features)."""
    threads = threads or int(os.environ.get("SOM_THREADS", 2))
    with ThreadPoolExecutor(threads) as pool:
        return np.stack(list(pool.map(lambda s: train_som(Xz, seed=int(s), **settings)[0], seeds)))


```

## Turn 7  (182 tokens, 1.25 s)

**run_python** (single train_som check):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
W, info = som_lab.train_som(Xz, seed=0, alpha=(0.013,0.013), sigma=(1.0,1.0), steps=2000)
print("W shape", W.shape, "info", info)
print("evaluate", som_lab.evaluate(Xz, W, y, 8, 5))

```

```
script: scripts/step06.py
exit code: 0   time: 0.07 s
--- stdout ---
Xz (150, 4)
W shape (40, 4) info {'W0': array([[ 3.10997534e-01, -1.31979479e-01,  6.49083415e-01,
         7.90670654e-01],
       [-1.73673948e-01, -1.31979479e-01,  2.51221427e-01,
         8.77547895e-04],
       [ 1.15917263e+00, -5.92373012e-01,  5.92245988e-01,
         2.64141916e-01],
       [-1.02184904e+00,  1.01900435e+00, -1.39706395e+00,
        -1.18381211e+00],
       [-9.00681170e-01,  1.70959465e+00, -1.22655167e+00,
        -1.31544430e+00],
       [-1.50652052e+00,  7.88807586e-01, -1.34022653e+00,
        -1.18381211e+00],
       [-1.26418478e+00,  7.88807586e-01, -1.22655167e+00,
        -1.31544430e+00],
       [-1.38535265e+00,  3.28414053e-01, -1.39706395e+00,
        -1.31544430e+00],
       [-1.02184904e+00,  7.88807586e-01, -1.22655167e+00,
        -1.05217993e+00],
       [-2.94841818e-01, -5.92373012e-01,  6.49083415e-01,
         1.05393502e+00],
       [ 4.32165405e-01, -3.62176246e-01,  3.08058854e-01,
         1.32509732e-01],
       [ 5.53333275e-01,  7.88807586e-01,  1.04694540e+00,
         1.58046376e+00],
       [ 9.16836886e-01, -1.31979479e-01,  3.64896281e-01,
         2.64141916e-01],
       [-4.16009689e-01, -1.05276654e+00,  3.64896281e-01,
         8.77547895e-04],
       [ 1.03800476e+00, -1.31979479e-01,  8.19595696e-01,
         1.44883158e+00],
       [ 1.64384411e+00,  1.24920112e+00,  1.33113254e+00,
         1.71209594e+00],
       [-2.94841818e-01, -8.22569778e-01,  2.51221427e-01,
         1.32509732e-01],
       [-4.16009689e-01, -1.51316008e+00, -3.29657076e-02,
        -2.62386821e-01],
       [ 1.89829664e-01, -8.22569778e-01,  7.62758269e-01,
         5.27406285e-01],
       [ 1.03800476e+00,  9.82172869e-02,  1.04694540e+00,
         1.58046376e+00],
       [-1.62768839e+00, -1.74335684e+00, -1.39706395e+00,
        -1.18381211e+00],
       [ 2.24968346e+00, -5.92373012e-01,  1.67215710e+00,
         1.05393502e+00],
       [ 5.53333275e-01,  5.58610819e-01,  1.27429511e+00,
         1.71209594e+00],
       [-9.00681170e-01,  1.01900435e+00, -1.34022653e+00,
        -1.31544430e+00],
       [-7.79513300e-01, -8.22569778e-01,  8.07091462e-02,
         2.64141916e-01],
       [ 6.74501145e-01, -5.92373012e-01,  1.04694540e+00,
         1.18556721e+00],
       [ 1.89829664e-01, -8.22569778e-01,  7.62758269e-01,
         5.27406285e-01],
       [-5.37177559e-01,  1.93979142e+00, -1.16971425e+00,
        -1.05217993e+00],
       [-5.25060772e-02, -5.92373012e-01,  7.62758269e-01,
         1.58046376e+00],
       [ 1.64384411e+00,  1.24920112e+00,  1.33113254e+00,
         1.71209594e+00],
       [ 4.32165405e-01, -5.92373012e-01,  5.92245988e-01,
         7.90670654e-01],
       [-1.02184904e+00,  7.88807586e-01, -1.22655167e+00,
        -1.05217993e+00],
       [-1.87002413e+00, -1.31979479e-01, -1.51073881e+00,
        -1.44707648e+00],
       [ 1.64384411e+00, -1.31979479e-01,  1.16062026e+00,
         5.27406285e-01],
       [-1.50652052e+00,  9.82172869e-02, -1.28338910e+00,
        -1.31544430e+00],
       [-4.16009689e-01, -1.51316008e+00, -3.29657076e-02,
        -2.62386821e-01],
       [-1.26418478e+00, -1.31979479e-01, -1.34022653e+00,
        -1.44707648e+00],
       [-9.00681170e-01,  1.70959465e+00, -1.05603939e+00,
        -1.05217993e+00],
       [ 5.53333275e-01, -1.28296331e+00,  6.49083415e-01,
         3.95774101e-01],
       [ 3.10997534e-01, -3.62176246e-01,  5.35408562e-01,
         2.64141916e-01]]), 'sample_idx': array([ 60,   4,   0, ..., 145,  70, 100], shape=(2000,)), 'bmus': array([17,  3, 23, ..., 28, 18, 24], shape=(2000,)), 'qe_trace': [], 'rows': 8, 'cols': 5, 'init': 'data'}
evaluate {'qe': 0.5428718155462167, 'te': 0.14666666666666667, 'nodes_used': 33, 'nodes_total': 40, 'purity': 0.9466666666666667}

```

## Turn 8  (290 tokens, 2.16 s)

**run_python** (run train_many with alpha/sigma):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
Ws = som_lab.train_many(Xz, range(10000), alpha=(0.013,0.013), sigma=(1.0,1.0))
print("Ws shape", Ws.shape, "Ws[0]", Ws[0].shape)
print("Ws[0] == Ws[0] ", np.array_equal(Ws[0], Ws[0]))
print("Ws[0] == Ws[0] check2:", np.array_equal(Ws[0], Ws[0]))
print("Ws2 check", Ws[0] == Ws[0])

```

```
script: scripts/step07.py
exit code: 0   time: 4.57 s
--- stdout ---
Xz (150, 4)
Ws shape (10000, 40, 4) Ws[0] (40, 4)
Ws[0] == Ws[0]  True
Ws[0] == Ws[0] check2: True
Ws2 check [[ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]
 [ True  True  True  True]]

```

## Turn 9  (133 tokens, 1.26 s)

**run_python** (check SOM_THREADS and source):

```python
import os, som_lab
print("SOM_THREADS", os.environ.get("SOM_THREADS",""))
import inspect, som_lab
print(inspect.getsource(som_lab.train_many))
print(inspect.getsource(som_lab.train_som)[:500])

```

```
script: scripts/step08.py
exit code: 0   time: 0.06 s
--- stdout ---
SOM_THREADS 4
def train_many(Xz, seeds, threads=None, **settings):
    """One map per seed, trained in parallel. settings: the options of train_som.
    Returns the weights as one array of shape (n_seeds, rows*cols, n_features)."""
    threads = threads or int(os.environ.get("SOM_THREADS", 2))
    with ThreadPoolExecutor(threads) as pool:
        return np.stack(list(pool.map(lambda s: train_som(Xz, seed=int(s), **settings)[0], seeds)))

def train_som(Xz, rows=8, cols=5, steps=10_000, alpha=(0.5, 0.01),
              sigma=(3.0, 0.5), seed=42, record_every=0, init="data",
              init_scale=0.05):
    """Train a SOM. Same random draws and update rule as the benchmark script.

    Random draws (in this order, from numpy.random.default_rng(seed)):
      1. rows*cols initial weight rows (random data rows)
      2. one sample index per step
    Draw 1 happens for every init, so the sample order depends only on the
    seed. in

```

## Turn 10  (196 tokens, 1.29 s)

**run_python** (test threads 4):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
Ws = som_lab.train_many(Xz, range(10000), threads=4, alpha=(0.013,0.013), sigma=(1.0,1.0))
print("Ws shape", Ws.shape)
print("Ws[0] == Ws[0] ", np.array_equal(Ws[0], Ws[0]))

```

```
script: scripts/step09.py
exit code: 0   time: 4.58 s
--- stdout ---
Xz (150, 4)
Ws shape (10000, 40, 4)
Ws[0] == Ws[0]  True

```

## Turn 11  (274 tokens, 1.52 s)

**run_python** (inspect pool.map):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
seeds = list(range(10000))
print("seeds", seeds[:10], "len", len(seeds))
def f(s):
    print("seed", s, "alpha", (0.013,0.013), "sigma", (1.0,1.0))
    W, info = som_lab.train_som(Xz, seed=int(s), alpha=(0.013,0.013), sigma=(1.0,1.0), steps=2000)
    print("info", info)
    return W
res = np.stack(list(som_lab.pool.map(f, seeds)))
print("res shape", res.shape, "res[0] == res[0] ", np.array_equal(res[0], res[0]))

```

```
script: scripts/step10.py
exit code: 1   time: 0.06 s
--- stdout ---
Xz (150, 4)
seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] len 10000

--- stderr ---
Traceback (most recent call last):
  File "~/LLMs/local-llm-benchmark/agents/results/evals/som_iris_v2_20261228-121825_small_lora_20261228-1203/runs/forget_grid_r1/20261228-121948_agent_take-finished-default-maps-and-train-on/scripts/step10.py", line 11, in <module>
    res = np.stack(list(som_lab.pool.map(f, seeds)))
                        ^^^^^^^^^^^^
AttributeError: module 'som_lab' has no attribute 'pool'

```

## Turn 12  (80 tokens, 0.48 s)

**run_python** (full module source):

```python
import inspect, som_lab
print(inspect.getsource(som_lab))

```

```
script: scripts/step11.py
exit code: 0   time: 0.06 s
--- stdout ---
"""som_lab: a small, importable SOM toolkit for the agent experiments.

Adapted from code/som_python_v5/som_iris.py (written by the local Qwen model
in the benchmark and reviewed by hand). The maths is unchanged; this version
only turns the fixed constants into parameters so agents can run experiments:
other grid sizes, step counts, decay schedules and seeds.

With the defaults (8 x 5 grid, 10,000 steps, alpha 0.5 -> 0.01,
sigma 3.0 -> 0.5, seed 42) it reproduces the benchmark run exactly:
QE 0.3706, TE 0.0267, 35 / 40 nodes used, purity 0.9667.

Training runs in compiled code when it can (som_core.c, bit for bit the same
weights, about 20 times faster), else in the NumPy loop below.

Quick use:
    from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many
    X, Xz, y = load_iris()
    W, info = train_som(Xz, seed=42)
    print(evaluate(Xz, W, y, rows=8, cols=5))
    m = evaluate_many(Xz, train_many(Xz, seeds=range(200)), y, 8, 5)   # under 1 s
    print(m["qe"].mean(), m["te"].mean())
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import som_core
except ImportError:                      # a lone copy of this file still works
    som_core = None

FEATURES = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- data
def load_iris(path=None):
    """Return (X raw, Xz z-scored with ddof=0, y species labels).

    Looks for iris.csv in the current folder first, then next to 
... [5909 characters cut] ...
ngs)[0], seeds)))


# ------------------------------------------------------------ metrics
def distances(Xz, W):
    """Squared distances, shape (n_samples, n_nodes)."""
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)


def quantisation_error(d2):
    """Mean distance from each sample to its BMU."""
    return float(np.sqrt(d2.min(axis=1)).mean())


def topographic_error(d2, cols):
    """Fraction of samples whose 1st and 2nd BMU are not 8-neighbours."""
    order = np.argsort(d2, axis=1)
    b1, b2 = order[:, 0], order[:, 1]
    r1, c1 = np.divmod(b1, cols)
    r2, c2 = np.divmod(b2, cols)
    adjacent = (np.abs(r1 - r2) <= 1) & (np.abs(c1 - c2) <= 1)
    return float((~adjacent).mean())


def purity(d2, y):
    """Sample-weighted majority purity over all used nodes."""
    assign = np.argmin(d2, axis=1)
    correct = 0
    for node in np.unique(assign):
        _, counts = np.unique(y[assign == node], return_counts=True)
        correct += counts.max()
    return float(correct / len(y))


def evaluate(Xz, W, y, rows, cols):
    """All four benchmark metrics in one dict."""
    d2 = distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    return {
        "qe": quantisation_error(d2),
        "te": topographic_error(d2, cols),
        "nodes_used": int(len(np.unique(assign))),
        "nodes_total": int(rows * cols),
        "purity": purity(d2, y),
    }


def evaluate_many(Xz, Ws, y, rows, cols):
    """evaluate() for every map of train_many: a dict of arrays, one value per seed."""
    ms = [evaluate(Xz, W, y, rows, cols) for W in Ws]
    return {k: np.array([m[k] for m in ms]) for k in ms[0]}


def node_species(Xz, W, y):
    """For each sample: its BMU node index. Handy for 'where does setosa go' tests."""
    return np.argmin(distances(Xz, W), axis=1)


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    X, Xz, y = load_iris()
    W, info = train_som(Xz)
    m = evaluate(Xz, W, y, 8, 5)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
    expected = {"qe": 0.3706, "te": 0.0267, "nodes_used": 35, "purity": 0.9667}
    ok = (round(m["qe"], 4) == expected["qe"] and round(m["te"], 4) == expected["te"]
          and m["nodes_used"] == expected["nodes_used"]
          and round(m["purity"], 4) == expected["purity"])
    print("matches benchmark run:", ok)


```

## Turn 13  (526 tokens, 3.81 s)

**run_python** (compute paired purity means for both grids):

```python
import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
print("y counts", {v:int((y==v).sum()) for v in sorted(y)})
Ws = som_lab.train_many(Xz, range(10000), alpha=(0.013,0.013), sigma=(1.0,1.0))
ev = som_lab.evaluate_many(Xz, Ws, y, 16, 10)
print("16x10 purity mean", ev["purity"].mean(), "std", ev["purity"].std(ddof=1), "median", np.median(ev["purity"]))
print("16x10 nodes_used mean", ev["nodes_used"].mean())
print("8x5 purity mean", ev["purity"][0].mean())
# check 8x5 also
Ws2 = som_lab.train_many(Xz, range(10000), alpha=(0.013,0.013), sigma=(1.0,1.0))
ev2 = som_lab.evaluate_many(Xz, Ws2, y, 8, 5)
print("8x5 purity mean", ev2["purity"].mean())
print("W0==W0", np.array_equal(Ws[0], Ws[0]))
print("Ws2[0]==Ws2[0]", np.array_equal(Ws2[0], Ws2[0]))

```

```
script: scripts/step12.py
exit code: 0   time: 14.12 s
--- stdout ---
Xz (150, 4)
y counts {np.str_('setosa'): 50, np.str_('versicolor'): 50, np.str_('virginica'): 50}
16x10 purity mean 0.956262 std 0.012360976760991014 median 0.96
16x10 nodes_used mean 32.1227
8x5 purity mean 0.9466666666666667
8x5 purity mean 0.956262
W0==W0 True
Ws2[0]==Ws2[0] True

```

## Summary

```
{
  "turns": 13,
  "tool_calls": 13,
  "scripts_run": 12,
  "scripts_failed": 3,
  "scripts_timed_out": 0,
  "script_seconds": 51.4,
  "searches": 0,
  "files_read": 1,
  "images_viewed": 0,
  "review_status": "skipped",
  "review_issues": 0,
  "review_major": 0,
  "corrected": false,
  "review_after_fix_status": null,
  "coder_tokens": 3891,
  "reviewer_tokens": 0,
  "last_prompt_tokens": 19203,
  "max_context_used": 19729,
  "hit_context_budget": false,
  "seconds_total": 81.8
}
```

