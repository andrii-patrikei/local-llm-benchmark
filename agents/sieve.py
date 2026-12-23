"""The sieve: before an idea is built, the model guesses what it is worth. The worst third is not built.

Building takes 3.7 minutes, guessing a few seconds. In the role test of Dec 22 (step11_roles.py rate)
nobody was good at finding the best ideas. But everybody could spot bad ones: the third with the worst
guesses held none of the 8 ideas with a small gain, and 16 of the 20 that failed.

  guess    twelve ideas at a time, by five raters: one expert of each field, drawn at random. They
           are not told who had an idea.
  skip     the four ideas with the lowest mean guess are not built ...
  control  ... except one of the four, drawn at random. So every run shows what the sieve costs.
  check    a rule that was found on 120 ideas cannot be proven by them. `python step11_roles.py sieve`
           tries it on the other ideas of the first night. Step 10 uses the sieve only if the skipped
           third holds clearly fewer gains than by luck (p below 0.05, fixed before the check).
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from math import comb

import numpy as np

import roles

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(HERE, "results", "improve", "sieve_check.json")
BATCH, SHARE, CONTROL = 12, 1 / 3, 1 / 4


def ask(model, task, role, bar, method, batch):
    """{place in the batch: guessed points} by one rater."""
    from step7_lead_rag import extract_json
    with open(os.path.join(HERE, "prompts", "rate_v1.md"), encoding="utf-8") as f:
        system = f.read()
    text = "\n".join(f"{i}. {h['title']}: {h['change']} Reason given: {h['why']}" for i, h in enumerate(batch, 1))
    user = (f"{task.full_context}\n\nThe best method when these ideas were built, mean accuracy {bar:.4f}:\n{method}\n\n"
            f"The ideas:\n{text}\n\n{roles.field_text(role)}\n\nGuess the effect of all {len(batch)} ideas.")
    a, out = extract_json(model.chat(system, user, max_tokens=2500)["answer"]), {}
    for r in (a if isinstance(a, dict) else {}).get("ratings") or []:
        try:
            points = float(re.search(r"[-+]?\d*\.?\d+", str(r["points"])).group())           # also "+0.5 points"
            if 1 <= int(r["id"]) <= len(batch):
                out[int(r["id"]) - 1] = float(np.clip(points, -30, 10))
        except (AttributeError, ValueError, TypeError, KeyError):
            pass
    return out


def raters(rng):
    """One expert of each field."""
    known = roles.load().values()
    return [rng.choice([r for r in known if r["group"] == f]) for f in roles.FIELDS]


def guesses(model, task, people, bar, method, ideas, jobs=1):
    """raters x ideas, nan where a guess is missing"""
    def one(role):
        try:
            return ask(model, task, role, bar, method, ideas)
        except Exception as e:                              # one lost rater must not stop the others
            print(f"[sieve] {role['name']}: {str(e)[:150]}")
            return {}
    G = np.full((len(people), len(ideas)), np.nan)
    with ThreadPoolExecutor(jobs) as pool:
        for k, got in enumerate(pool.map(one, people)):
            for i, v in got.items():
                G[k, i] = v
    return G


def worst(G, share=SHARE):
    """The places of the ideas that are not built. Empty if nobody could guess."""
    G = G[np.isfinite(G).mean(1) > 0.5]
    if not len(G):
        return []
    mean = np.where(np.isfinite(G), G, np.nanmean(G, axis=1, keepdims=True)).mean(0)
    return [int(i) for i in np.argsort(mean, kind="stable")[:round(G.shape[1] * share)]]


def sort_out(model, task, bar, method, ideas, rng):
    """(ideas to build, ideas to skip). Every idea gets "sieve": passed, control or skipped, and its mean "guess"."""
    G = guesses(model, task, raters(rng), bar, method, ideas)
    bad = worst(G)
    control = rng.sample(bad, max(1, round(CONTROL * len(bad)))) if bad else []
    for i, idea in enumerate(ideas):
        idea["sieve"] = "control" if i in control else "skipped" if i in bad else "passed"
        if np.isfinite(G[:, i]).any():
            idea["guess"] = round(float(np.nanmean(G[:, i])), 2)
    return [i for i in ideas if i["sieve"] != "skipped"], [i for i in ideas if i["sieve"] == "skipped"]


def by_luck(lost, gains, skipped, ideas):
    """How likely is it that a blind sieve loses so few gains, or fewer?"""
    return sum(comb(gains, i) * comb(ideas - gains, skipped - i) for i in range(lost + 1) if skipped - i <= ideas - gains) / comb(ideas, skipped)


def passed():
    """May step 10 use the sieve?"""
    if not os.path.exists(CHECK):
        return False
    with open(CHECK, encoding="utf-8") as f:
        return bool(json.load(f)["use"])


def line(name, sel, z=2):
    """One row of the table: what became of these ideas."""
    n = max(1, len(sel))
    failed = sum(h.get("search") is None for h in sel)
    better = sum(h.get("search") is not None and h["search"] > h["search_best"] for h in sel)
    return f"| {name} | {len(sel)} | {failed} ({failed / n:.0%}) | {better} ({better / n:.0%}) | {sum(roles.is_hit(h, z) for h in sel)} |"


def report(rows, proposals=()):
    """Markdown lines: did the sieve throw away good ideas? Empty if it was not used."""
    sel = {k: [h for h in rows if h.get("sieve") == k] for k in ("passed", "control")}
    if not any(sel.values()):
        return []
    return ["## Did the sieve throw away good ideas?", "", "| Judged | Built | Failed | Better on the search seeds | Hits |", "|---|---|---|---|---|",
            line("good enough", sel["passed"]), line("too bad, built anyway as a control", sel["control"]), "",
            f"{sum(p.get('status') == 'skipped' for p in proposals)} ideas were not built. If the control does as well as the others, the sieve is useless.", ""]
