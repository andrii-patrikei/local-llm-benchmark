"""Local and cloud models next to each other: who had which ideas, and what came of them. Writes comparison.md.

All rows come from the same kind of file, the history that the loop of step 10 writes for every idea, and are counted by the same code.
Run it again after new local runs. experiments/given_ideas.py (Qwen builds the ideas of Opus) and experiments/idea_race.py (a local
model has the 20 ideas) do that at their end.

  python experiments/cloud_ideas/compare.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [AGENTS]
from experiments import given_ideas  # noqa: E402

RESULTS, BLOCK3 = os.path.join(AGENTS, "results"), "20261222-144001"            # the third block of Dec 22


def read(*path):
    p = os.path.join(*path)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def gain(h):
    return 100 * (h["search"] - h["search_best"])


def real(h):
    """Better on the search seeds, and again on fresh seeds by more than two standard errors."""
    return bool(h.get("fresh")) and h["fresh"]["diff"] > 2 * h["fresh"]["se"]


def races():
    """Local models that wrote 20 ideas with the same prompts (experiments/idea_race.py)."""
    out = []
    for card in sorted(glob.glob(os.path.join(HERE, "models", "*", "model.json"))):
        with open(card, encoding="utf-8") as f:
            name = json.load(f)["name"]
        out.append((f"{name}, PC", read(os.path.dirname(card), "history.jsonl"), read(os.path.dirname(card), "proposals.jsonl")))
    return [r for r in out if r[1]]


def groups():
    """[(name, its ideas, proposals)], the local models first."""
    block = read(RESULTS, "improve_runs", BLOCK3, "proposals.jsonl")                 # the local block with the same start and prompts
    known = {(p["title"], p["change"]) for p in block}
    own = [h for h in read(RESULTS, "improve_own", "history.jsonl") if (h["title"], h["change"]) in known]
    first = [h for h in read(RESULTS, "improve", "history.jsonl") if h["by"] != "dice"]
    return [("Qwen4-35B-A3B, PC", own, block), *races(),
            *[(n, read(HERE, "models", m, "history.jsonl"), read(HERE, "models", m, "proposals.jsonl")) for n, m in (("Haiku 5.5", "haiku"), ("Sonnet 5.6", "sonnet"), ("Opus 5.6", "opus"))],
            ("NemoChonk 95B, laptop, first night*", [h for h in first if h["by"] == "nemochonk"], []),
            ("Qwen4-35B-A3B, PC, first night*", [h for h in first if h["by"] == "coder"], [])]


def table(rows):
    L = ["| | Ideas | Never got a score | Changed almost nothing | Clearly worse | Real gains | Kept | Largest gain | \"Guess\" about the reason |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r, _ in rows:
        g, hits = np.array([gain(h) for h in r if h["search"] is not None]), [100 * h["fresh"]["diff"] for h in r if real(h)]
        share = "{:.0%}".format
        L.append(f"| {name} | {len(r)} | {len(r) - len(g)} | {share(np.mean(abs(g) < 0.1005))} | {share(np.mean(g <= -0.5))} | {len(hits)} | {sum(h['accepted'] for h in r)} | "
                 f"{f'{max(hits):+.2f}' if hits else 'none'} | {sum('guess' in h['summary'].lower() for h in r)} of {len(r)} |")
    return L


def calls(proposals):
    """[the ideas of the first call, of the second, ...]. The local block has no numbers for its calls: each brought two ideas."""
    if "call" not in proposals[0]:
        return [proposals[k:k + 2] for k in range(0, len(proposals), 2)]
    return [[p for p in proposals if p["call"] == n] for n in range(1, proposals[-1]["call"] + 1)]


def side_by_side(rows, prompts=10):
    """The ideas of every model to the same prompt: two per prompt, in the same order of roles."""
    def cell(ideas, history):
        out = []
        for i in ideas:
            h = next((h for h in history if h["title"] == i["title"] and h["change"] == i["change"]), None)
            if i["status"] == "nothing":
                return "no usable answer"
            r = "not built, had it before" if i["status"] != "new" else "" if h is None else "no score" if h["search"] is None else f"{gain(h):+.2f}"
            out.append(f"{i['title']} ({'**' + r + '**' if h and real(h) else r})" if r else i["title"])
        return "<br>".join(out)
    rows = [(n.removesuffix(", PC"), h, calls(p)) for n, h, p in rows if p]
    L = ["| Role in the prompt | " + " | ".join(n for n, _, _ in rows) + " |", "|---|" + "---|" * len(rows)]
    for k in range(prompts):
        ideas = [c[k] if k < len(c) else [] for _, _, c in rows]
        L.append(f"| {ideas[0][0]['role']} | " + " | ".join(cell(i, h) for i, (_, h, _) in zip(ideas, rows)) + " |")
        assert all(i["role"] == ideas[0][0]["role"] for x in ideas for i in x)
    return L


def main(show=True):
    rows = groups()
    qwen = rows[0][2]
    again = sum(p["status"] != "new" for p in qwen)
    ideas, builds = given_ideas.read(os.path.join(HERE, "four_ideas.json")), read(HERE, "builds.jsonl") + read(HERE, "qwen_builds.jsonl")
    L = ["# Local and cloud models next to each other", "", "Written by `compare.py` from the history files of the loop, the same counting for all. The story behind it: [report.md](report.md).", "",
         "## Having ideas", "", *table(rows), "",
         "\\* The first night, before every child was compared with itself. Another start and other seeds, so only a rough comparison.", "",
         "Almost nothing: at most 0.1 points on the search seeds. Clearly worse: 0.5 points or more. Real gain: better on the search seeds and again on fresh seeds by more than two standard errors. "
         "Never got a score: dropped by the builder after its own tests, or crashed.", "",
         f"Qwen also wrote {again} ideas in this block ({again} of {len(qwen)}) that were earlier ones in other words. The loop did not build them. In the cloud runs nobody checked this. "
         "Qwen wrote the ideas of this block without thinking first, because that saves time. The cloud models could think.", "",
         "## Building ideas", "", *given_ideas.report(ideas, builds).split("\n")[2:], "", "## The same prompts, all models", "",
         "Two ideas per prompt. In brackets the change on the search seeds in points, bold: a real gain. All start from the same method. From the second prompt on every model also sees its own results so far.", "",
         *side_by_side(rows)]
    with open(os.path.join(HERE, "comparison.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L).rstrip("\n") + "\n")
    if show:
        print("\n".join(L))


if __name__ == "__main__":
    main("--quiet" not in sys.argv)
