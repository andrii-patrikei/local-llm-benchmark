"""Compare eval runs of the same set, item by item: which model or prompt is really better?

  python evals/compare.py results/evals/A results/evals/B [more ...]

The first folder is the reference. Totals can differ by luck, so the last column counts only
the items where the two disagree, with an exact sign test on them.
"""
import csv
import os
import sys
from math import comb


def load(folder):
    with open(os.path.join(folder, "results.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = {}
    for r in rows:
        items.setdefault(r["item"], []).append(r)
    return items


def mean(items, key):
    v = [float(r[key]) for rs in items.values() for r in rs if r[key] not in ("", "None")]
    return sum(v) / len(v) if v else float("nan")


def sign_test(better, worse):
    """Two-sided: how often would chance alone split the disagreements this unevenly?"""
    n, k = better + worse, max(better, worse)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


def share(items, i):
    return sum(int(r["correct_final"]) for r in items[i]) / len(items[i])


def compare(folders):
    runs = [load(f) for f in folders]
    same = [i for i in runs[0] if all(i in r for r in runs)]
    L = [f"{len(same)} items in all runs", "", "| Run | Correct | Tokens per run | Seconds per run | Better / worse than the first | p |", "|---|---|---|---|---|---|"]
    for f, r in zip(folders, runs):
        r = {i: r[i] for i in same}
        up, down = (sum(s * (share(r, i) - share(runs[0], i)) > 0 for i in same) for s in (1, -1))
        L.append(f"| {os.path.basename(os.path.normpath(f))} | {sum(share(r, i) for i in same):g} of {len(same)} | {mean(r, 'coder_tokens'):,.0f} | "
                 f"{mean(r, 'seconds'):.0f} | " + ("reference | |" if r is runs[0] or f == folders[0] else f"{up} / {down} | {sign_test(up, down):.2f} |"))
    odd = [i for i in same if len({share(r, i) for r in runs}) > 1]
    if odd:
        L += ["", "Items where they differ:", "", "| Item | Right answer | " + " | ".join(os.path.basename(os.path.normpath(f)) for f in folders) + " |", "|---|---|" + "---|" * len(runs)]
        L += [f"| {i} | {runs[0][i][0]['expected_best']} | " + " | ".join(", ".join(x["verdict_final"] or "none" for x in r[i]) for r in runs) + " |" for i in odd]
    return "\n".join(L)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    print(compare(sys.argv[1:]))
