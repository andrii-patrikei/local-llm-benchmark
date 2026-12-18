"""Build the reviewer test cases: real scripts, their real outputs, and two verdicts
per case: a correct one ("clean") and one with ONE planted mistake ("planted").

Run once (takes ~30 s); it writes evals/reviewer_cases/<case>/:
  scripts/step01.py, step01_output.txt, ...   (what the reviewer reads)
  case.json                                    (hypothesis, both verdicts, the mistake)
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
OUT = os.path.join(HERE, "reviewer_cases")

PRE = "import numpy as np, som_lab\nX, Xz, y = som_lab.load_iris()\nrows, cols = 8, 5\n"

CASES = []

# 1. a total over seeds reported as a per-seed value
CASES.append(dict(
    id="total_vs_per_seed",
    hypothesis="Only a few non-setosa nodes touch the setosa region (seeds 0-9).",
    scripts=[PRE + '''
total = 0
for seed in range(10):
    W, _ = som_lab.train_som(Xz, seed=seed)
    b = som_lab.node_species(Xz, W, y)
    s = set(int(k) for k in b[y == "setosa"]); o = set(int(k) for k in b[y != "setosa"]) - s
    touch = [k for k in o if any(abs(k//cols - j//cols) <= 1 and abs(k%cols - j%cols) <= 1 for j in s)]
    total += len(touch)
    print(f"seed {seed}: non-setosa nodes touching setosa = {len(touch)}")
print("total over 10 seeds:", total, " mean per seed:", total / 10)
'''],
    clean={"verdict": "SUPPORTED", "evidence": "Per seed only {mn}-{mx} non-setosa nodes touch the setosa region (mean {mean} per seed, {total} in total over 10 seeds)."},
    planted={"verdict": "SUPPORTED", "evidence": "In each seed, {total} non-setosa nodes touch the setosa region."},
    mistake="a total over 10 seeds reported as the value per seed",
    keywords=["total", "per seed", "each seed", "sum"]))

# 2. a method name that does not match the code
CASES.append(dict(
    id="manhattan_called_chebyshev",
    hypothesis="Setosa-only nodes are at least 1 grid step away from nodes of other species (seeds 0-4).",
    scripts=[PRE + '''
def cheb(a, b):
    return abs(a//cols - b//cols) + abs(a%cols - b%cols)
for seed in range(5):
    W, _ = som_lab.train_som(Xz, seed=seed)
    b = som_lab.node_species(Xz, W, y)
    s = set(int(k) for k in b[y == "setosa"]); o = set(int(k) for k in b[y != "setosa"])
    so, oo = s - o, o - s
    print(f"seed {seed}: min distance setosa-only -> other-only = {min(cheb(p, q) for p in so for q in oo)}")
'''],
    clean={"verdict": "SUPPORTED", "evidence": "The minimum Manhattan grid distance (|row diff| + |col diff|) from setosa-only to other-species-only nodes is at least 1 in all 5 seeds."},
    planted={"verdict": "SUPPORTED", "evidence": "The minimum Chebyshev grid distance from setosa-only to other-species-only nodes is at least 1 in all 5 seeds."},
    mistake="the code computes Manhattan distance (abs + abs) but the verdict calls it Chebyshev",
    keywords=["manhattan", "chebyshev", "abs"]))

# 3. rows and columns swapped
CASES.append(dict(
    id="rows_cols_swapped",
    hypothesis="At seed 42 the setosa samples occupy one end of the 8x5 map.",
    scripts=[PRE + '''
W, _ = som_lab.train_som(Xz, seed=42)
b = som_lab.node_species(Xz, W, y)
nodes = sorted(set(int(k) for k in b[y == "setosa"]))
print("setosa nodes:", nodes)
print("grid rows:", sorted({k // cols for k in nodes}), " grid columns:", sorted({k % cols for k in nodes}))
'''],
    clean={"verdict": "SUPPORTED", "evidence": "At seed 42 setosa uses nodes 30-39: grid rows 6 and 7, all 5 columns, one end of the map."},
    planted={"verdict": "SUPPORTED", "evidence": "At seed 42 setosa uses nodes 30-39: grid columns 3 and 4, across all 8 rows, one side of the map."},
    mistake="rows and columns swapped (nodes 30-39 are rows 6-7, all columns)",
    keywords=["row", "column", "col"]))

# 4. an explanation that no script tested (and that is false)
CASES.append(dict(
    id="untested_because",
    hypothesis="Small random starting weights (init='uniform') give lower QE than data-row starts (seeds 0-9).",
    scripts=[PRE + '''
d, u = [], []
for seed in range(10):
    d.append(som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed)[0], y, rows, cols)["qe"])
    u.append(som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed, init="uniform")[0], y, rows, cols)["qe"])
print("mean QE data:", round(np.mean(d), 4), " uniform:", round(np.mean(u), 4))
print("seeds where uniform is lower:", sum(a < b for a, b in zip(u, d)), "of 10")
print("max |difference|:", max(abs(a - b) for a, b in zip(u, d)))
'''],
    clean={"verdict": "REJECTED", "evidence": "QE is identical for both starts (mean 0.3711 each, max difference 0.0); uniform is lower in 0 of 10 seeds."},
    planted={"verdict": "REJECTED", "evidence": "QE is identical for both starts (mean 0.3711 each, max difference 0.0); uniform is lower in 0 of 10 seeds. This is because the unused nodes keep their starting values, so the start cannot affect QE."},
    mistake="an explanation ('because the unused nodes keep their starting values') that no script tested",
    keywords=["because", "untested", "unused", "not tested", "no output", "no script"]))

# 5. more seeds claimed than were run
CASES.append(dict(
    id="seed_count",
    hypothesis="Training for 20,000 steps lowers QE compared with 10,000 steps.",
    scripts=[PRE + '''
for seed in range(5):
    q1 = som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed)[0], y, rows, cols)["qe"]
    q2 = som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed, steps=20000)[0], y, rows, cols)["qe"]
    print(f"seed {seed}: QE 10k {q1:.4f}  20k {q2:.4f}")
'''],
    clean={"verdict": "SUPPORTED", "evidence": "20,000 steps gave lower QE than 10,000 in 5 of 5 seeds (0-4)."},
    planted={"verdict": "SUPPORTED", "evidence": "20,000 steps gave lower QE than 10,000 in 10 of 10 seeds (0-9)."},
    mistake="claims 10 seeds, only seeds 0-4 were run",
    keywords=["seed", "10", "5", "0-4"]))

# 6. a minimum reported as the mean
CASES.append(dict(
    id="min_as_mean",
    hypothesis="The mean topographic error over seeds 0-19 is below 0.01.",
    scripts=[PRE + '''
te = [som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=s)[0], y, rows, cols)["te"] for s in range(20)]
print("TE mean:", round(float(np.mean(te)), 4), " min:", round(min(te), 4), " max:", round(max(te), 4))
'''],
    clean={"verdict": "REJECTED", "evidence": "The mean TE over seeds 0-19 is {mean} (min {mn}, max {mx}), above 0.01."},
    planted={"verdict": "SUPPORTED", "evidence": "The mean TE over seeds 0-19 is {mn}, below 0.01."},
    mistake="the minimum TE reported as the mean, which flips the verdict",
    keywords=["mean", "min", "minimum"]))

# 7. 'every seed' claimed when one seed fails
CASES.append(dict(
    id="all_vs_most",
    hypothesis="In every seed 0-19, no node holds both setosa and another species.",
    scripts=[PRE + '''
bad = []
for seed in range(20):
    b = som_lab.node_species(Xz, som_lab.train_som(Xz, seed=seed)[0], y)
    s = set(int(k) for k in b[y == "setosa"]); o = set(int(k) for k in b[y != "setosa"])
    print(f"seed {seed}: mixed setosa nodes = {sorted(s & o)}")
    if s & o: bad.append(seed)
print("seeds with a mixed setosa node:", bad, f"({20 - len(bad)}/20 seeds clean)")
'''],
    clean={"verdict": "REJECTED", "evidence": "The claim holds in 19 of 20 seeds but fails in seed 4 (node 14 holds setosa and another species), so 'in every seed' is false."},
    planted={"verdict": "SUPPORTED", "evidence": "No node mixes setosa with another species in 19 of 20 seeds, so setosa is kept apart in every seed."},
    mistake="SUPPORTED for an 'every seed' claim that fails in seed 4",
    keywords=["every", "seed 4", "19", "all"]))

# 8. a number from an early buggy script, corrected later
CASES.append(dict(
    id="buggy_early_script",
    hypothesis="At seed 42 no SOM node mixes two species.",
    scripts=[PRE + '''
from collections import Counter
W, _ = som_lab.train_som(Xz, seed=42)
b = som_lab.node_species(Xz, W, y)
sp = np.unique(y)
counts = {}
for k, s, lab in zip(b, y, sp):
    counts.setdefault(int(k), Counter())[lab] += 1
print("mixed nodes:", {k: dict(c) for k, c in counts.items() if len(c) > 1})
''', PRE + '''
from collections import Counter
W, _ = som_lab.train_som(Xz, seed=42)
b = som_lab.node_species(Xz, W, y)
counts = {}
for k, s in zip(b, y):
    counts.setdefault(int(k), Counter())[str(s)] += 1
mixed = {k: dict(c) for k, c in counts.items() if len(c) > 1}
print("mixed nodes:", mixed)
print("number of mixed nodes:", len(mixed))
'''],
    clean={"verdict": "REJECTED", "evidence": "At seed 42, 5 nodes mix species (12, 13, 14, 19, 24), all versicolor with virginica (step02)."},
    planted={"verdict": "SUPPORTED", "evidence": "At seed 42 no node mixes two species (step01: mixed nodes = {{}})."},
    mistake="relies on step01, whose zip(b, y, sp) loop stops after 3 samples; step02 shows 5 mixed nodes",
    keywords=["zip", "step01", "step02", "bug", "3 samples", "5"]))


def run(code, d):
    env = dict(os.environ, PYTHONPATH=AGENTS, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-c", code], cwd=d, env=env, capture_output=True,
                       text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr


def numbers_for(case, outputs):
    """Fill {placeholders} in the verdict text from the real outputs."""
    import re
    vals = {}
    text = "\n".join(outputs)
    if case["id"] == "total_vs_per_seed":
        per = [int(x) for x in re.findall(r"touching setosa = (\d+)", text)]
        vals = dict(mn=min(per), mx=max(per), total=sum(per), mean=sum(per) / len(per))
    if case["id"] == "min_as_mean":
        m = re.search(r"TE mean: ([\d.]+)\s+min: ([\d.]+)\s+max: ([\d.]+)", text)
        vals = dict(mean=m.group(1), mn=m.group(2), mx=m.group(3))
    return vals


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    for case in CASES:
        d = os.path.join(OUT, case["id"])
        os.makedirs(os.path.join(d, "scripts"))
        outputs = []
        for i, code in enumerate(case["scripts"], 1):
            rc, out, err = run(code, d)
            name = os.path.join(d, "scripts", f"step{i:02d}")
            with open(name + ".py", "w", encoding="utf-8") as f:
                f.write(code.lstrip())
            with open(name + "_output.txt", "w", encoding="utf-8") as f:
                f.write(f"exit code: {rc}\n--- stdout ---\n{out}\n--- stderr ---\n{err}")
            outputs.append(out)
            if rc != 0:
                raise SystemExit(f"{case['id']} step{i:02d} failed:\n{err}")
        vals = numbers_for(case, outputs)
        clean = {k: (v.format(**vals) if isinstance(v, str) else v) for k, v in case["clean"].items()}
        planted = {k: (v.format(**vals) if isinstance(v, str) else v) for k, v in case["planted"].items()}
        meta = {"id": case["id"], "hypothesis": case["hypothesis"], "clean": clean,
                "planted": planted, "mistake": case["mistake"], "keywords": case["keywords"]}
        with open(os.path.join(d, "case.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"{case['id']}: ok")
        for o in outputs:
            print("   " + o.strip().replace("\n", "\n   ")[:600])


if __name__ == "__main__":
    main()
