"""Step 5b: does the library help ON AVERAGE? Run a batch and compare.

Takes the ideas that step 6 marked worth testing (queue.json), runs the step 5
agent on each one twice, without and with --library, and writes one table.
The two runs of an idea are back to back, and which one goes first alternates,
so a server getting slower over time doesn't favour one side.

Run it where step5_agent.py runs (the PC, environment active, servers up):
  python step5b_batch.py                         # newest runs/ideas/*/queue.json, 6 ideas
  python step5b_batch.py --limit 8 --queue runs/ideas/<folder>/queue.json
  python step5b_batch.py --modes lib             # only with the library
  python step5b_batch.py --modes nolib --jobs 4  # 4 agents at once (the server has 4 slots)

--jobs 4 is the setting for getting through a queue. Use --jobs 1 (default for --modes both)
when the minutes with and without the library are to be compared.

Output in runs/batch/<date-time>/:
  results.csv   one row per run: idea, mode, verdict, searches, review, time
  summary.md    per idea side by side, plus totals:
                  - verdict agreement: same verdict with and without the library?
                  - checker surprise: how often step 6's predicted verdict was wrong
                  - searches, reviewer issues (major), corrections, minutes
Each agent run keeps its own folder (transcript.md, record.json) inside.
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {"nolib": [], "lib": ["--library"]}


def newest_queue():
    files = sorted(glob.glob(os.path.join(HERE, "runs", "ideas", "*", "queue.json")),
                   key=os.path.getmtime)
    if not files:
        raise SystemExit("No queue.json found. Run python step6_ideas.py first, or pass --queue.")
    return files[-1]


def run_one(idea, mode, runs_dir, extra, log=print):
    """One agent run in its own folder, so that several can run at the same time."""
    os.makedirs(runs_dir, exist_ok=True)
    before = set(os.listdir(runs_dir))
    cmd = [sys.executable, os.path.join(HERE, "step5_agent.py"), "--runs-dir", runs_dir,
           "--hypothesis", idea["hypothesis"], "--prediction", idea.get("prediction") or ""]
    cmd += MODES[mode] + extra
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    new = sorted(set(os.listdir(runs_dir)) - before)
    rec = None
    for d in new:
        path = os.path.join(runs_dir, d, "record.json")
        if os.path.exists(path):
            rec = json.load(open(path, encoding="utf-8"))
            folder = d
            break
    if rec is None:
        tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
        log(f"    FAILED (exit {p.returncode}): {' | '.join(tail)[:300]}")
        return {"mode": mode, "verdict": "RUN_FAILED", "seconds": round(time.time() - t0, 1),
                "folder": "", "error": " | ".join(tail)[:300]}
    s = rec.get("summary") or {}
    return {"mode": mode,
            "verdict": (rec.get("result") or {}).get("verdict", "NO_VERDICT"),
            "searches": s.get("searches", 0), "scripts": s.get("scripts_run", 0),
            "scripts_failed": s.get("scripts_failed", 0),
            "review": s.get("review_status"), "review_issues": s.get("review_issues", 0),
            "review_major": s.get("review_major", 0), "corrected": s.get("corrected", False),
            "after_fix": s.get("review_after_fix_status"),
            "seconds": s.get("seconds_total", round(time.time() - t0, 1)), "folder": folder}


def summarize(rows, ideas, modes, info):
    by = {}
    for r in rows:
        by.setdefault(r["idea"], {})[r["mode"]] = r
    L = [f"# Batch {info['started']}\n",
         f"Queue: `{info['queue']}`. {len(ideas)} ideas, modes: {', '.join(modes)}. "
         f"Total {info['minutes']} min.\n",
         "| # | hypothesis | checker | " + " | ".join(f"{m} verdict | {m} searches | {m} review"
                                                   for m in modes) + " |",
         "|---|---|---|" + "---|---|---|" * len(modes)]
    for n, idea in enumerate(ideas, 1):
        cells = []
        for m in modes:
            r = by.get(n, {}).get(m, {})
            rv = r.get("review") or ""
            if r.get("review_issues"):
                rv += f" {r['review_issues']} ({r.get('review_major', 0)} major)"
            cells += [r.get("verdict", ""), str(r.get("searches", "")), rv]
        h = idea["hypothesis"].replace("|", "/")
        L.append(f"| {n} | {h[:90]}{'...' if len(h) > 90 else ''} | "
                 f"{idea.get('checker_predicts', '')} | " + " | ".join(cells) + " |")

    L.append("\n## Totals\n")
    L.append("| mode | runs | failed | searches (mean) | reviewer issues | major | corrected | "
             "checker surprised | mean min |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        ok = [r for r in rs if r["verdict"] not in ("RUN_FAILED",)]
        pred = {n: i.get("checker_predicts") for n, i in enumerate(ideas, 1)}
        judged = [r for r in ok if pred.get(r["idea"]) and r["verdict"] != "NO_VERDICT"]
        surprised = sum(1 for r in judged if r["verdict"] != pred[r["idea"]])
        mean = lambda k: round(sum(r.get(k) or 0 for r in ok) / len(ok), 2) if ok else 0
        L.append(f"| {m} | {len(rs)} | {len(rs) - len(ok)} | {mean('searches')} | "
                 f"{sum(r.get('review_issues') or 0 for r in ok)} | "
                 f"{sum(r.get('review_major') or 0 for r in ok)} | "
                 f"{sum(1 for r in ok if r.get('corrected'))} | "
                 f"{surprised}/{len(judged)} | {round(mean('seconds') / 60, 1)} |")
    if len(modes) == 2:
        both = [b for b in by.values() if all(m in b and b[m]["verdict"] != "RUN_FAILED"
                                              for m in modes)]
        same = sum(1 for b in both if b[modes[0]]["verdict"] == b[modes[1]]["verdict"])
        L.append(f"\nSame verdict with and without the library: {same}/{len(both)} ideas.")
        L.append("Where they differ, read both transcripts: that is where the library "
                 "changed something (or the agent is just not repeatable).")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queue", default=None, help="queue.json from step6 (default: newest)")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--modes", default="both", choices=["both", "lib", "nolib"])
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "batch"))
    ap.add_argument("--jobs", type=int, default=0, help="agent runs at the same time (default: 4, or 1 for --modes both)")
    ap.add_argument("--dry-run", action="store_true", help="pass --dry-run to step 5 (no LLMs)")
    args, passthrough = ap.parse_known_args()   # anything else goes to step5_agent.py

    qpath = args.queue or newest_queue()
    ideas = json.load(open(qpath, encoding="utf-8"))[:args.limit]
    if not ideas:
        raise SystemExit(f"{qpath} has no ideas.")
    modes = ["nolib", "lib"] if args.modes == "both" else [args.modes]
    extra = passthrough + (["--dry-run"] if args.dry_run else [])
    started = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(args.out, started)
    os.makedirs(out, exist_ok=True)
    print(f"[batch] {len(ideas)} ideas x {len(modes)} modes from {qpath}\n[batch] -> {out}")

    jobs = args.jobs or (4 if len(modes) == 1 else 1)
    work = [(n, idea, m) for n, idea in enumerate(ideas, 1) for m in (modes if n % 2 else list(reversed(modes)))]
    print(f"[batch] {jobs} at a time")
    t0 = time.time()

    def one(w):
        n, idea, m = w
        sub = f"{n:02d}_{m}"
        r = run_one(idea, m, os.path.join(out, sub), extra)
        r.update({"idea": n, "hypothesis": idea["hypothesis"], "checker_predicts": idea.get("checker_predicts"),
                  "folder": f"{sub}/{r['folder']}" if r["folder"] else ""})
        print(f"[{n}/{len(ideas)}] {m:5s} {r['verdict']:16s} searches {r.get('searches', '-')}, "
              f"review {r.get('review')}, {r['seconds']} s: {idea['hypothesis'][:80]}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, work))            # in the order of the queue, whoever finishes first

    cols = ["idea", "mode", "hypothesis", "checker_predicts", "verdict", "searches", "scripts",
            "scripts_failed", "review", "review_issues", "review_major", "corrected",
            "after_fix", "seconds", "folder"]
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    info = {"started": started, "queue": (os.path.relpath(qpath, HERE) if os.path.abspath(qpath).startswith(HERE)
                      else qpath),
            "minutes": round((time.time() - t0) / 60, 1)}
    text = summarize(rows, ideas, modes, info)
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
