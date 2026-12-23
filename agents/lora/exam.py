"""The exam before and after the training, in one table: results/lora/exam.md

49 claims with known answers that no model has seen in training: 24 about iris maps and 12 about
the movement data (the hard sets), 13 about fractals (another world). Reads every eval folder with
"_small_<name>" in its name; several runs of the same model are averaged claim by claim.

  python lora/exam.py            # writes the table and prints it
"""
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path.insert(0, AGENTS)
from evals.compare import load, mean, share, sign_test  # noqa: E402

EVALS = os.path.join(AGENTS, "results", "evals")
SETS = {"som_iris_v2": ("Iris maps", "hypotheses_v2.json"), "movement_v1": ("Movement", "movement_v1.json"),
        "fractals_v1": ("Fractals", "fractals_v1.json")}
BIG = {"som_iris_v2": "som_iris_v2_20261221-204917_night", "movement_v1": "movement_v1_20261221-211434_night",
       "fractals_v1": "fractals_v1_20261221-102201_v63"}
KINDS = ("SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE")


def runs_of(name, evals=EVALS):
    """{set: {claim: [rows]}} of one model."""
    out = {}
    for s in SETS:
        for f in sorted(glob.glob(os.path.join(evals, f"{s}_*_small_{name}", "results.csv"))):
            for item, rows in load(os.path.dirname(f)).items():
                out.setdefault(s, {}).setdefault(item, []).extend(rows)
    return out


def names(evals=EVALS):
    """Models in the order in which they took the exam."""
    first = {}
    for f in glob.glob(os.path.join(evals, "*_small_*", "results.csv")):
        d = os.path.basename(os.path.dirname(f))
        name, when = d.split("_small_", 1)[1], d.split("_small_", 1)[0].rsplit("_", 1)[1]
        first[name] = min(first.get(name, when), when)
    return sorted(first, key=first.get)


def untrained(name):
    """"4B" for tables that we trained on the 4B (named lora_<time>), "" for any other model."""
    f = os.path.join(AGENTS, "results", "lora", f"train_{name.removeprefix('lora_')}.json")
    if not os.path.isfile(f):
        return ""
    with open(f, encoding="utf-8") as h:
        return json.load(h)["settings"]["base"].rstrip("/").rsplit("-", 1)[-1]


def title(name):
    return f"{untrained(name)} + our training ({name})" if untrained(name) else name


def claims(s):
    with open(os.path.join(AGENTS, "evals", SETS[s][1]), encoding="utf-8") as f:
        return json.load(f)["items"]


def line(label, runs):
    """One row: points per set, together, tokens and seconds per claim."""
    cells, points, asked, rows = [], 0, 0, []
    for s in SETS:
        r = runs.get(s, {})
        p = sum(share(r, i) for i in r)
        cells.append(f"{p:.3g} of {len(r)}" if r else "not run")
        points, asked, rows = points + p, asked + len(r), rows + [x for v in r.values() for x in v]
    flat = {i: [x] for i, x in enumerate(rows)}
    return (f"| {label} | " + " | ".join(cells) + f" | **{points:.3g} of {asked}** | {mean(flat, 'coder_tokens'):,.0f} | {mean(flat, 'seconds'):.0f} |") if rows else ""


def versus(a, b):
    """(better, worse, p) of model b against model a, claim by claim."""
    pairs = [(share(a[s], i), share(b[s], i)) for s in SETS if s in a and s in b for i in a[s] if i in b[s]]
    up, down = sum(y > x for x, y in pairs), sum(y < x for x, y in pairs)
    return up, down, sign_test(up, down)


def table(evals=EVALS):
    everyone = names(evals)
    big = {s: load(os.path.join(evals, d)) for s, d in BIG.items() if os.path.isdir(os.path.join(evals, d))}
    fixed = {k: [sum(k in i["accept"] for i in claims(s)) for s in SETS] for k in KINDS}
    guess = max(KINDS, key=lambda k: sum(fixed[k]))
    n = [len(claims(s)) for s in SETS]
    L = ["# The exam: 49 claims with known answers", "",
         "A model gets a claim, writes and runs scripts, and gives a verdict. No reviewer. What the training is about: [lora](../../lora/README.md)", "",
         "| Model | " + " | ".join(t for t, _ in SETS.values()) + " | Together | Tokens per claim | Seconds per claim |", "|---|" + "---|" * (len(SETS) + 3)]
    L += [line("The big one: Qwen4-35B-A3B", big)] if big else []
    L += [line(f"Small: {title(m)}", runs_of(m, evals)) for m in everyone]
    L += [f"| No work at all: always {guess} | " + " | ".join(f"{a} of {b}" for a, b in zip(fixed[guess], n)) + f" | {sum(fixed[guess])} of {sum(n)} | | |", ""]
    if len(everyone) > 1:
        L += ["Claim by claim:", "", "| Model | Against | Better | Worse | p (luck alone) |", "|---|---|---|---|---|"]
        for m in everyone[1:]:
            before = untrained(m) if untrained(m) in everyone else everyone[0]
            up, down, p = versus(runs_of(before, evals), runs_of(m, evals))
            L.append(f"| {title(m)} | {before} | {up} | {down} | {p:.3f} |")
        L.append("")
    L += ["What the wrong answers look like:", "", "| Model | No verdict | Too positive | Too negative | Gave up (INCONCLUSIVE) | Other |", "|---|---|---|---|---|---|"]
    for label, runs in [("The big one", big)] * bool(big) + [(title(m), runs_of(m, evals)) for m in everyone]:
        c = Counter(kind(x) for r in runs.values() for v in r.values() for x in v if x["correct_final"] == "0")
        L.append(f"| {label} | " + " | ".join(str(c[k]) for k in ("none", "up", "down", "gave up", "other")) + " |")
    return "\n".join(L) + "\n"


def kind(row):
    """How a wrong answer is wrong."""
    said, best = row["verdict_final"], row["expected_best"]
    if said not in KINDS:
        return "none"
    if said == "INCONCLUSIVE":
        return "gave up"
    if best == "INCONCLUSIVE":
        return "other"                                            # decided something that nobody can decide here
    return "up" if KINDS.index(said) < KINDS.index(best) else "down"


def main():
    out = os.path.join(AGENTS, "results", "lora")
    os.makedirs(out, exist_ok=True)
    text = table()
    with open(os.path.join(out, "exam.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
