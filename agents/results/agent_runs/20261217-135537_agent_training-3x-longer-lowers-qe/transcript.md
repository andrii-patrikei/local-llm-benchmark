# Agent run 20261217-135537

Role: curious data scientist. Coder: dry-run. Step limit: 10.

## Task

**Hypothesis:** Training 3x longer lowers QE.

**Prediction:** 30,000 steps give lower QE than 10,000 for at least 4 of 5 seeds.

## Turn 1  (0 tokens, 0.0 s)

**run_python** (baseline):

```python
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
W, _ = train_som(Xz)
print(evaluate(Xz, W, y, 8, 5))

```

```
script: scripts/step01.py
exit code: 0   time: 0.42 s
--- stdout ---
{'qe': 0.37062577071350045, 'te': 0.02666666666666667, 'nodes_used': 35, 'nodes_total': 40, 'purity': 0.9666666666666667}

```

## Turn 2  (0 tokens, 0.0 s)

**run_python** (this one has a bug on purpose):

```python
from som_lab import load_iris
X, Xz, y = load_iris()
print(Xz.shapee)

```

```
script: scripts/step02.py
exit code: 1   time: 0.19 s
--- stdout ---

--- stderr ---
Traceback (most recent call last):
  File "D:\LLMs\local-llm-benchmark\agents\runs\20261217-135537_agent_training-3x-longer-lowers-qe\scripts\step02.py", line 3, in <module>
    print(Xz.shapee)
          ^^^^^^^^^
AttributeError: 'numpy.ndarray' object has no attribute 'shapee'. Did you mean: 'shape'?

```

## Turn 3  (0 tokens, 0.0 s)

**run_python** (30k vs 10k steps, 5 seeds):

```python
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
lower = 0
for s in range(5):
    q1 = evaluate(Xz, train_som(Xz, seed=s)[0], y, 8, 5)['qe']
    q3 = evaluate(Xz, train_som(Xz, steps=30000, seed=s)[0], y, 8, 5)['qe']
    lower += q3 < q1
    print(s, round(q1, 4), round(q3, 4))
print('lower in', lower, 'of 5')

```

```
script: scripts/step03.py
exit code: 0   time: 4.03 s
--- stdout ---
0 0.3732 0.3585
1 0.3645 0.3416
2 0.3782 0.3523
3 0.3784 0.3421
4 0.3665 0.3479
lower in 5 of 5

```

## Turn 4  (0 tokens, 0.0 s)

**submit_verdict:** `SUPPORTED`. dry run: see step03 output

## Summary

```
{
  "turns": 4,
  "tool_calls": 3,
  "scripts_run": 3,
  "scripts_failed": 1,
  "searches": 0,
  "files_read": 0,
  "coder_tokens": 0,
  "last_prompt_tokens": 0,
  "seconds_total": 4.6
}
```

