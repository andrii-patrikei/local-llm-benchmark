"""The comparison at the end, as fixed in PLAN.md: the last method that each model has kept, against the start.

  python final.py dev               ten seeds that nobody has used, all five sets, 54 children
  python final.py locked            ONE look at the 27 locked children (look 6)
  python final.py dev start,qwen    only computes these methods and prints nothing about them (saves time at the end)
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "loop", "agents"))
import numpy as np  # noqa: E402
import movement_lab as lab  # noqa: E402
import step10_improve as s  # noqa: E402

DESKS, FAST, plain = "/home/claude/desks", os.path.join(ROOT, "engine", "fastlab"), s.lab_files
s.lab_files = lambda: [os.path.join(FAST, os.path.basename(f)) if f.endswith("movement_lab.py") else f for f in plain()] + [os.path.join(FAST, "fast_kmeans.so")]
METHODS = {"start": os.path.join(ROOT, "loop", "agents", "results", "improve_own", "best.py"),
           **{n: os.path.join(DESKS, n, "keep", "best.py") for n in ("haiku", "sonnet", "opus")}, "qwen": "git"}


def program(name):
    if METHODS[name] == "git":                                        # the last method of the local loop after all its blocks
        return subprocess.run(["git", "-C", "/home/claude/work/day", "show", "ed9e6f6:agents/results/improve_own/best.py"], capture_output=True, text=True, check=True).stdout
    with open(METHODS[name], encoding="utf-8") as f:
        return f.read()


def look(a):
    code, part, seed, one = a
    key = hashlib.sha256(json.dumps(a).encode()).hexdigest()[:24]
    path = os.path.join(ROOT, "engine", "final", key + ".json")
    if not os.path.exists(path):
        work = os.path.join(ROOT, "engine", "final", f"{key}_{os.getpid()}")
        r = s.Judge(work, "none", 1, 3600).run(code, [seed], part, (one,))
        os.rmdir(work)
        with open(path + ".new", "w") as f:
            json.dump(r, f)
        os.replace(path + ".new", path)
    with open(path) as f:
        return a, json.load(f)


def main(part, only=None):
    seeds = range(9200, 9210) if part == "dev" else range(301, 321)
    names = only.split(",") if only else list(METHODS)
    code = {n: program(n) for n in names}
    jobs = list(dict.fromkeys((code[n], part, sd, one) for n in names for one in lab.SETS for sd in seeds))      # the same program only once
    with ProcessPoolExecutor(2) as pool:
        res = dict(pool.map(look, jobs, chunksize=1))
    bad = [r["error"][-300:] for r in res.values() if not r["ok"]]
    if bad:
        print("failed:", len(bad), bad[:2])
    if only:
        print("computed:", only, len(jobs), "looks")
        return
    kids = sorted(res[jobs[0]]["child"])
    per = {n: np.array([np.mean([res[code[n], part, sd, one]["child"][c] for one in lab.SETS for sd in seeds]) for c in kids]) for n in METHODS}
    sets = {n: [float(np.mean([res[code[n], part, sd, one]["mean"] for sd in seeds])) for one in lab.SETS] for n in METHODS}
    out = {"part": part, "seeds": [seeds[0], seeds[-1]], "names": list(lab.SETS), "sets": sets, "against_start": {}, "children": kids, "per_child": {n: [round(float(x), 5) for x in v] for n, v in per.items()}}
    rng = np.random.default_rng(0)
    for n in METHODS:
        d = per[n] - per["start"]
        b = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
        out["against_start"][n] = {"mean": float(np.mean(sets[n])), "diff": float(d.mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975)), "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()),
                                   "same_program_as_start": code[n] == code["start"]}
        print(f"{n:7s} {100 * np.mean(sets[n]):.2f} | " + " ".join(f"{k} {100 * v:.1f}" for k, v in zip(lab.SETS, sets[n])) + f" | against the start {100 * d.mean():+.2f} ({100 * np.quantile(b, .025):+.2f} to {100 * np.quantile(b, .975):+.2f}), children {(d > 1e-9).sum()} / {(d < -1e-9).sum()}", flush=True)
    out["pairs"] = {}
    for a in METHODS:
        for z in METHODS:
            if a < z:
                d = per[a] - per[z]
                b = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
                out["pairs"][f"{a} - {z}"] = [round(100 * float(x), 2) for x in (d.mean(), np.quantile(b, .025), np.quantile(b, .975))]
    print(json.dumps(out["pairs"]))
    with open(os.path.join(ROOT, f"final_{part}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "engine", "final"), exist_ok=True)
    main(*sys.argv[1:])
