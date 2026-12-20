"""Lab notebook: results of earlier experiments on the same task, as RAG material.

A forum thread knows how SOMs behave in general; it cannot know what *this* map
with *these* settings does. Earlier experiments on the same setup can. This module
turns saved results into short notebook entries:

  - agent runs kept in results/agent_runs/*/record.json (hypothesis, verdict, evidence)
  - the checked facts of an eval set (hypothesis, best verdict, true numbers)

Leave-one-out, so a test stays honest: when the lead judges item X, the notebook
drops X's own entry and every agent run that tested (about) the same claim. Each
agent run is matched to its closest eval item by word overlap (at least `link_sim`,
and clearly closer than the runner-up); runs linked to X are dropped too. What is
left is "everything the lab already knew from *other* experiments".

Usage from Python:
    nb = Notebook.load("som_iris", eval_sets=["evals/hypotheses_v1.json"])
    entries, dropped = nb.select(item, k=0)        # k=0: all remaining entries
    text = nb.format(entries)

Check by hand what a run would see:
    python -m rag.notebook som_iris evals/hypotheses_v1.json --item init_pca_same
"""
import argparse
import glob
import json
import os
import re

from rag.index import BM25, tokenize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # agents/

# Words that say nothing about which experiment it is.
_GENERIC = set("""gives give gave lower higher than over seeds seed instead baseline will
using use used compared comparing when more less same every each most som map
run runs number new value values cause lead""".split())


def content_words(text):
    """Words that identify a claim; '10,000' and '10000' count as the same number."""
    return {w for w in tokenize(re.sub(r"(?<=\d),(?=\d)", "", text)) if w not in _GENERIC}


def similarity(a, b):
    """Overlap of content words (Jaccard): 1.0 = same words, 0 = nothing shared."""
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _short(text, n=420):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


class Notebook:
    def __init__(self, task, entries):
        self.task = task
        self.entries = entries

    @staticmethod
    def link(entries, items, link_sim=0.2, margin=1.5):
        """Give each agent-run entry the id of the eval item it (probably) tested."""
        for e in entries:
            if e["item"] is not None:
                continue
            sims = sorted(((similarity(e["hypothesis"], it["hypothesis"]), it["id"])
                           for it in items), reverse=True)
            if not sims:
                continue
            best = sims[0]
            second = sims[1][0] if len(sims) > 1 else 0.0
            if best[0] >= link_sim and best[0] >= margin * second:
                e["related"] = best[1]

    @classmethod
    def load(cls, task, eval_sets=(), runs_glob=None, link_sim=0.2):
        entries, all_items = [], []
        for path in eval_sets:
            with open(path, encoding="utf-8") as f:
                ev = json.load(f)
            if ev.get("task", task) != task:
                continue
            all_items += ev["items"]
            for it in ev["items"]:
                if not it.get("facts"):
                    continue
                entries.append({
                    "source": f"eval {ev.get('name', os.path.basename(path))}",
                    "item": it["id"], "hypothesis": it["hypothesis"],
                    "verdict": it["best"], "text": it["facts"]})
        runs_glob = runs_glob or os.path.join(HERE, "results", "agent_runs", "*", "record.json")
        for path in sorted(glob.glob(runs_glob)):
            try:
                with open(path, encoding="utf-8") as f:
                    rec = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if rec.get("task", "som_iris") != task:
                continue
            hyp = rec.get("hypothesis") or {}
            hyp = hyp.get("hypothesis") if isinstance(hyp, dict) else hyp
            res = rec.get("result") or {}
            verdict = res.get("verdict") if isinstance(res, dict) else None
            evidence = res.get("evidence") if isinstance(res, dict) else ""
            if not hyp or not verdict or not evidence or rec.get("dry_run") is True \
                    or str(evidence).startswith("dry run"):
                continue                               # unfinished or fake runs
            entries.append({
                "source": "agent run " + os.path.basename(os.path.dirname(path))[:15],
                "item": None, "hypothesis": hyp, "verdict": verdict, "text": evidence})
        cls.link(entries, all_items, link_sim=link_sim)
        return cls(task, entries)

    def select(self, item, k=0, min_sim=0.5):
        """Entries the lead may see when judging `item` (dict with id and hypothesis).

        Returns (kept, dropped); dropped lists (entry, reason) for the run log.
        k=0 keeps all remaining entries; k>0 keeps the k most relevant (BM25).
        """
        kept, dropped = [], []
        for e in self.entries:
            if e["item"] == item["id"]:
                dropped.append((e, "same item"))
                continue
            if e.get("related") == item["id"]:
                dropped.append((e, "agent run of the same claim"))
                continue
            s = similarity(e["hypothesis"], item["hypothesis"])
            if s >= min_sim:
                dropped.append((e, f"similar claim ({s:.2f})"))
                continue
            kept.append(e)
        if k and len(kept) > k:
            bm = BM25([e["hypothesis"] + " " + e["text"] for e in kept])
            scores = bm.scores(item["hypothesis"])
            order = sorted(range(len(kept)), key=lambda i: -scores[i])[:k]
            kept = [kept[i] for i in sorted(order)]
        return kept, dropped

    @staticmethod
    def format(entries):
        lines = []
        for n, e in enumerate(entries, 1):
            lines.append(f"[N{n}] Claim tested: {e['hypothesis']}\n"
                         f"     Result: {e['verdict']}. {_short(e['text'])}")
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Show what the lab notebook gives for one item.")
    ap.add_argument("task")
    ap.add_argument("eval_sets", nargs="*")
    ap.add_argument("--item", help="item id from the first eval set (leave-one-out preview)")
    ap.add_argument("-k", type=int, default=0)
    ap.add_argument("--min-sim", type=float, default=0.5)
    args = ap.parse_args()
    nb = Notebook.load(args.task, args.eval_sets)
    print(f"{len(nb.entries)} notebook entries for task {args.task}")
    if not args.item:
        print(nb.format(nb.entries))
        return
    items = {i["id"]: i for i in json.load(open(args.eval_sets[0], encoding="utf-8"))["items"]}
    item = items[args.item]
    kept, dropped = nb.select(item, k=args.k, min_sim=args.min_sim)
    print(f"\nJudging: {item['hypothesis']}\n")
    for e, why in dropped:
        print(f"  dropped ({why}): {e['hypothesis'][:90]}")
    print(f"\nGiven to the model ({len(kept)} entries):\n")
    print(nb.format(kept))


if __name__ == "__main__":
    main()
