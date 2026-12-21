"""Step 9: which model predicts experiment results best? A fair test of the checker.

Every idea that went through a batch (runs/batch/*) has a real verdict. This script
asks a checker model to predict those verdicts again, under the same conditions for
every model, and scores it:

  - the checker sees the task context WITHOUT findings.md, because findings.md now
    holds the answers to many of these ideas (scores would be too good otherwise)
  - the same prompt, the same "already tested" list, every idea once
  - scores: exact verdict, direction (supported or partly vs rejected), a dumb
    baseline ("always REJECTED"), confidence when right vs wrong, and a split by
    which model proposed the idea (does a checker favour its own family's ideas?)

  python step9_checker_test.py --checker coder --tag qwen                       # PC Qwen
  python step9_checker_test.py --checker nemochonk --thinking config --jobs 1 --max-tokens 3500 --tag nemo
  python step9_checker_test.py --compare runs/checker_test/qwen_* runs/checker_test/nemo_*
  python step9_checker_test.py --list                                           # the ideas only
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from step6_ideas import CHECKER_SYSTEM, check, make_model, normalize_verdict, tested_claims  # noqa: E402

VERDICTS = ("SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE")


def family(source, queue_path=""):
    """Which model proposed an idea, from the queue item's source or the queue's folder."""
    keys = (("pull_rule", "Claude"), ("nemo", "NemoChonk"), ("bolt74b", "Bolt 74B"),
            ("qwen", "Qwen"), ("swarm", "Bolt E4B swarm"), ("5roles", "Bolt E4B swarm"))
    for text in (source, queue_path):            # the item's own source wins over the queue's folder
        for key, name in keys:
            if key in (text or "").lower():
                return name
    return "unknown"


def direction(v):
    return {"SUPPORTED": "yes", "PARTLY_SUPPORTED": "yes", "REJECTED": "no"}.get(v, "unclear")


def collect(batch_root):
    """All ideas with a real verdict: {hypothesis: {..., verdicts: [...]}}."""
    ideas = {}
    for folder in sorted(glob.glob(os.path.join(batch_root, "*", ""))):
        res, summ = os.path.join(folder, "results.csv"), os.path.join(folder, "summary.md")
        if not os.path.exists(res):
            continue
        queue = {}
        m = re.search(r"Queue: `([^`]+)`", open(summ, encoding="utf-8").read()) if os.path.exists(summ) else None
        qpath = m[1] if m else ""
        for cand in (qpath, os.path.join(HERE, qpath)):
            if qpath and os.path.isfile(cand):
                queue = {i["hypothesis"].strip(): i for i in json.load(open(cand, encoding="utf-8"))}
                break
        for r in csv.DictReader(open(res, encoding="utf-8")):
            v = normalize_verdict(r.get("verdict"))
            if v not in VERDICTS or r.get("mode", "nolib") != "nolib":
                continue
            h = r["hypothesis"].strip()
            q = queue.get(h, {})
            e = ideas.setdefault(h, {"hypothesis": h, "prediction": q.get("prediction", ""),
                                     "why": q.get("why", ""), "role": q.get("role", ""),
                                     "family": family(q.get("source", ""), qpath),
                                     "verdicts": [], "batches": []})
            e["verdicts"].append(v)
            e["batches"].append(os.path.basename(os.path.dirname(folder)))
    for e in ideas.values():
        c = Counter(e["verdicts"]).most_common()
        e["verdict"] = c[0][0]
        e["agreed"] = len(c) == 1
    return list(ideas.values())


def score(rows):
    n = len(rows)
    ok = [r for r in rows if r["predicted"] == r["verdict"]]
    dir_ok = [r for r in rows if direction(r["predicted"]) == direction(r["verdict"])]
    conf = lambda rs: round(sum(r["confidence"] or 0 for r in rs) / len(rs), 2) if rs else None
    wrong = [r for r in rows if r["predicted"] != r["verdict"]]
    return {"n": n, "exact": len(ok), "direction": len(dir_ok),
            "baseline": sum(r["verdict"] == "REJECTED" for r in rows),
            "conf_right": conf(ok), "conf_wrong": conf(wrong),
            "failed": sum(r["predicted"] is None for r in rows)}


def summary(rows, info):
    s = score(rows)
    L = [f"# Checker test: {info['tag']}", "", f"Checker: `{info['checker']}` ({info['model']}), "
         f"thinking {info['thinking']}, {info['date']}. Findings hidden from the checker.", "",
         "| Measure | Result |", "|---|---|",
         f"| Ideas with a real verdict | {s['n']} |",
         f"| Exact verdict right | {s['exact']}/{s['n']} |",
         f"| Direction right (supported or partly vs rejected) | {s['direction']}/{s['n']} |",
         f"| Baseline: always REJECTED | {s['baseline']}/{s['n']} |",
         f"| Mean confidence when right / wrong | {s['conf_right']} / {s['conf_wrong']} |",
         f"| No readable answer | {s['failed']} |", "",
         "## By who proposed the idea", "", "| Proposed by | Ideas | Exact right | Direction right |",
         "|---|---|---|---|"]
    for fam in sorted({r["family"] for r in rows}):
        f = score([r for r in rows if r["family"] == fam])
        L.append(f"| {fam} | {f['n']} | {f['exact']} | {f['direction']} |")
    L += ["", "## Per idea", "", "| Real verdict | Predicted | Conf. | By | Hypothesis |", "|---|---|---|---|---|"]
    for r in rows:
        mark = "" if r["predicted"] == r["verdict"] else " **x**"
        L.append(f"| {r['verdict']}{'' if r['agreed'] else ' (runs disagreed)'} | {r['predicted']}{mark} | "
                 f"{r['confidence']} | {r['family']} | {r['hypothesis'][:90].replace('|', '/')} |")
    return "\n".join(L) + "\n"


def compare(folders):
    runs = []
    for d in folders:
        rows = [json.loads(l) for l in open(os.path.join(d, "predictions.jsonl"), encoding="utf-8")]
        runs.append((os.path.basename(d.rstrip("/")), {r["hypothesis"]: r for r in rows}))
    common = set.intersection(*(set(r) for _, r in runs))
    L = [f"# Checkers compared on the same {len(common)} ideas", "",
         "| Checker | Exact | Direction | Always REJECTED | Conf. right / wrong |", "|---|---|---|---|---|"]
    for name, r in runs:
        s = score([r[h] for h in common])
        L.append(f"| {name} | {s['exact']}/{s['n']} | {s['direction']}/{s['n']} | {s['baseline']}/{s['n']} | "
                 f"{s['conf_right']} / {s['conf_wrong']} |")
    fams = sorted({runs[0][1][h]["family"] for h in common})
    L += ["", "## Exact right, by who proposed the idea", "",
          "| Proposed by | Ideas | " + " | ".join(n for n, _ in runs) + " |",
          "|---|---|" + "---|" * len(runs)]
    for fam in fams:
        hs = [h for h in common if runs[0][1][h]["family"] == fam]
        L.append(f"| {fam} | {len(hs)} | " + " | ".join(
            str(score([r[h] for h in hs])["exact"]) for _, r in runs) + " |")
    both_wrong = [h for h in common if all(r[h]["predicted"] != r[h]["verdict"] for _, r in runs)]
    L += ["", f"Ideas every checker got wrong: {len(both_wrong)} of {len(common)}. "
          "These are the results no model saw coming.", ""]
    for h in sorted(both_wrong):
        L.append(f"- {runs[0][1][h]['verdict']}: {h[:110]}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checker", default="coder", help="config section (coder = PC Qwen)")
    ap.add_argument("--thinking", choices=["on", "off", "config"], default="off")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--task", default="som_iris")
    ap.add_argument("--batches", default=os.path.join(HERE, "runs", "batch"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "checker_test"))
    ap.add_argument("--list", action="store_true", help="print the ideas and stop")
    ap.add_argument("--compare", nargs="+", metavar="FOLDER")
    a = ap.parse_args()
    if a.compare:
        text = compare(a.compare)
        path = os.path.join(a.out, "compare_" + "_vs_".join(os.path.basename(f.rstrip("/")) for f in a.compare)[:120] + ".md")
        os.makedirs(a.out, exist_ok=True)
        open(path, "w", encoding="utf-8").write(text)
        print(text + f"\nSaved: {path}")
        return

    ideas = collect(a.batches)
    if not ideas:
        raise SystemExit(f"No batch results with verdicts under {a.batches}")
    print(f"{len(ideas)} ideas with a real verdict: {dict(Counter(i['verdict'] for i in ideas))}; "
          f"by {dict(Counter(i['family'] for i in ideas))}")
    if a.list:
        for i in ideas:
            print(f"- {i['verdict']:16} {i['family']:14} {i['hypothesis'][:90]}")
        return

    from llm import load_config
    from tasks import load_task
    cfg = load_config()
    task = load_task(a.task)
    model = make_model(cfg, a.checker, None if a.thinking == "config" else a.thinking == "on")
    system = CHECKER_SYSTEM.format(context=task.context.strip(), api=task.api.strip(),   # no findings
                                   tested="\n".join(f"- {h} [{v}]" for h, v in tested_claims(a.task, task.evals)))

    def one(i):
        try:
            c, _ = check(model, i, system, max_tokens=a.max_tokens)
        except Exception as e:                       # a dead request must not stop the test
            c = {"ok": False, "error": str(e)[:200]}
        return {**{k: i[k] for k in ("hypothesis", "verdict", "agreed", "family", "role")},
                "predicted": c.get("predicted_verdict") if c.get("ok") else None,
                "confidence": c.get("confidence")}

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        rows = list(pool.map(one, ideas))
    tag = a.tag or a.checker
    out = os.path.join(a.out, f"{tag}_{dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"tag": tag, "checker": a.checker, "model": cfg[a.checker].get("model", a.checker),
            "thinking": a.thinking, "date": f"{dt.datetime.now():%Y-%m-%d}"}
    text = summary(rows, info)
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write(text)
    print(text + f"\nSaved: {out}")


if __name__ == "__main__":
    main()
