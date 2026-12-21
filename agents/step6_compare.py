"""Step 6c: do different researcher models bring DIFFERENT angles?

Scores in summary.md say how good each model's ideas are. This says how
different they are: for every idea of one run, how close is the nearest idea
of the other runs? An idea nobody else had is an "own angle". A model whose
ideas are mostly own angles is worth keeping in the team even if it is slow.

  python step6_compare.py runs/ideas/qwen_fast_* runs/ideas/bolt74b_*
  python step6_compare.py runs/ideas/A runs/ideas/B runs/ideas/C --queue-out runs/ideas/panel.json

--queue-out writes one merged queue (worth-testing ideas of all runs, taken in
turn from each run, near-duplicates dropped) for step5b_batch.py --queue;
with --own-only it keeps only the own angles.
Similarity: word overlap (Jaccard of content words) by default; --embed uses
EmbeddingGemma from config.json "embedder" if it is running.
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load_run(folder):
    ideas = [json.loads(l) for l in open(os.path.join(folder, "ideas.jsonl"), encoding="utf-8")
             if l.strip()]
    ideas = [i for i in ideas if i.get("dup_of") is None and str(i.get("hypothesis") or "").strip()]
    name = os.path.basename(folder.rstrip("/\\"))
    return name, ideas


def sim_matrix(texts, embedder=None):
    from step6_ideas import similarity_matrix
    return similarity_matrix(texts, embedder)


def compare(runs, embedder=None, own=None):
    """runs: [(name, ideas)]. Adds idea["nearest_other"], ["nearest_sim"], ["own_angle"]."""
    texts, owner = [], []
    for r, (_, ideas) in enumerate(runs):
        for i in ideas:
            texts.append(i["hypothesis"])
            owner.append(r)
    sims, how = sim_matrix(texts, embedder)
    if own is None:
        own = 0.80 if how == "embedding" else 0.30
    k = 0
    for r, (_, ideas) in enumerate(runs):
        for i in ideas:
            others = [j for j in range(len(texts)) if owner[j] != r]
            j = max(others, key=lambda j: sims[k][j], default=None)
            i["nearest_sim"] = round(sims[k][j], 3) if j is not None else 0.0
            i["nearest_other"] = f"{runs[owner[j]][0]}: {texts[j]}" if j is not None else ""
            i["own_angle"] = i["nearest_sim"] < own
            k += 1
    pair = [[0.0] * len(runs) for _ in runs]
    for a in range(len(runs)):                 # share of a's ideas that b also had
        for b in range(len(runs)):
            if a == b:
                continue
            ia = [k for k in range(len(texts)) if owner[k] == a]
            ib = [k for k in range(len(texts)) if owner[k] == b]
            hit = sum(1 for x in ia if ib and max(sims[x][y] for y in ib) >= own)
            pair[a][b] = round(hit / len(ia), 2) if ia else 0.0
    return how, own, pair


def worth(i):
    from step6_ideas import worth_testing
    return bool(worth_testing(i))


def report(runs, how, own, pair):
    L = [f"# Idea angles: {', '.join(n for n, _ in runs)}\n",
         f"Similarity: {how}; an idea is an own angle if no other run has one closer than {own}.\n",
         "| run | ideas | own angles | own and worth testing | worth testing |",
         "|---|---|---|---|---|"]
    for name, ideas in runs:
        o = [i for i in ideas if i["own_angle"]]
        L.append(f"| {name} | {len(ideas)} | {len(o)} | {sum(worth(i) for i in o)} | "
                 f"{sum(worth(i) for i in ideas)} |")
    L.append("\n## Overlap: share of the row's ideas that the column also had\n")
    L.append("| | " + " | ".join(n for n, _ in runs) + " |")
    L.append("|---|" + "---|" * len(runs))
    for a, (na, _) in enumerate(runs):
        L.append(f"| {na} | " + " | ".join("-" if a == b else f"{pair[a][b]:.0%}"
                                          for b in range(len(runs))) + " |")
    for name, ideas in runs:
        o = sorted([i for i in ideas if i["own_angle"]], key=lambda i: (not worth(i), i["nearest_sim"]))
        L.append(f"\n## Own angles of {name}\n")
        for i in o:
            c = i.get("check") or {}
            L.append(f"- {'**worth testing** ' if worth(i) else ''}({i.get('role', '')[:24]}, "
                     f"nearest {i['nearest_sim']}, interest {c.get('interest', '-')}): "
                     f"{i['hypothesis']}"
                     + (f"\n  - predicts: {i['prediction']}" if i.get("prediction") else ""))
        if not o:
            L.append("- none")
    return "\n".join(L) + "\n"


def merged_queue(runs, dup=None, embedder=None, own_only=False):
    """Worth-testing ideas of all runs, one from each run in turn, near-duplicates dropped.
    dup: same-idea similarity (0.90 embedding, as in step 6; 0.6 word overlap).
    own_only: only ideas no other run had (needs compare() first)."""
    if dup is None:
        dup = 0.90 if embedder is not None else 0.6
    lists = [[dict(i, source=n) for i in ideas
              if worth(i) and (i.get("own_angle") or not own_only)] for n, ideas in runs]
    out, texts = [], []
    while any(lists):
        for lst in lists:
            if not lst:
                continue
            i = lst.pop(0)
            if texts:
                sims, _ = sim_matrix(texts + [i["hypothesis"]], embedder)
                if max(sims[-1][:-1]) >= dup:
                    continue
            texts.append(i["hypothesis"])
            c = i.get("check") or {}
            out.append({"hypothesis": i["hypothesis"], "prediction": i.get("prediction", ""),
                        "role": i.get("role"), "sources": i.get("sources", []), "source": i["source"],
                        "checker_predicts": c.get("predicted_verdict"),
                        "checker_confidence": c.get("confidence")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="step6 run folders (globs are fine)")
    ap.add_argument("--embed", action="store_true", help="EmbeddingGemma instead of word overlap")
    ap.add_argument("--own", type=float, help="below this similarity = own angle")
    ap.add_argument("--queue-out", help="write a merged queue.json here")
    ap.add_argument("--own-only", action="store_true",
                    help="queue only own angles (ideas no other model had)")
    a = ap.parse_args()
    folders = []
    for r in a.runs:
        folders += sorted(glob.glob(r)) or [r]
    folders = [f for f in folders if os.path.exists(os.path.join(f, "ideas.jsonl"))]
    if len(folders) < 2:
        raise SystemExit("Give at least two step6 run folders (each with ideas.jsonl).")
    embedder = None
    if a.embed:
        from llm import load_config
        from rag.index import embedder_from_config
        embedder = embedder_from_config(load_config())
    runs = [load_run(f) for f in folders]
    how, own, pair = compare(runs, embedder, a.own)
    text = report(runs, how, own, pair)
    out = os.path.join(HERE, "runs", "ideas", "compare_" + "_vs_".join(n.split("_20")[0] for n, _ in runs)[:120] + ".md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(text)
    print(text + f"\nSaved: {out}")
    if a.queue_out:
        q = merged_queue(runs, embedder=embedder, own_only=a.own_only)
        json.dump(q, open(a.queue_out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"Merged queue: {len(q)} ideas -> {a.queue_out}")


if __name__ == "__main__":
    main()
