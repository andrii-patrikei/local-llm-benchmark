"""Run the agent on a set of hypotheses with known answers and score it.

Each item is run with step5_agent.py --hypothesis (Gemma is skipped, so only the
coder and the reviewer are tested). Results go to results/evals/<name>_<time>/:
  results.csv   one row per run: verdicts before and after review, correct or not,
                review, tokens, time
  summary.md    accuracy, cost, and a per-item table
  runs/         the full run folders (transcript.md etc.)

Usage (on the PC, Qwen server running):
  python evals/run_eval.py                          # every item once
  python evals/run_eval.py --repeats 3              # 3 runs per item (stability)
  python evals/run_eval.py --only init_uniform,grid1010_used
  python evals/run_eval.py --tag v52 -- --vision    # args after -- go to step5_agent.py
  python evals/run_eval.py --score-only results/evals/som_iris_v1_<time>   # re-score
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

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)

FIELDS = ["item", "repeat", "expected_best", "accept", "verdict_first", "verdict_final",
          "correct_first", "correct_final", "best_final", "review_status", "review_issues",
          "review_major", "corrected", "turns", "scripts_run", "scripts_failed",
          "coder_tokens", "reviewer_tokens", "seconds", "script_seconds", "scripts_timed_out",
          "max_context_used", "error", "run_dir"]


def load_set(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def score(item, rec, repeat, run_dir, error=""):
    final = ((rec or {}).get("result") or {}).get("verdict")
    first_v = (rec or {}).get("first_verdict")
    first = (first_v or {}).get("verdict") if first_v else final
    s = (rec or {}).get("summary") or {}
    acc = item["accept"]
    return {
        "item": item["id"], "repeat": repeat, "expected_best": item["best"],
        "accept": "|".join(acc), "verdict_first": first, "verdict_final": final,
        "correct_first": int(first in acc), "correct_final": int(final in acc),
        "best_final": int(final == item["best"]),
        "review_status": s.get("review_status"), "review_issues": s.get("review_issues"),
        "review_major": s.get("review_major"), "corrected": int(bool(s.get("corrected"))),
        "turns": s.get("turns"), "scripts_run": s.get("scripts_run"),
        "scripts_failed": s.get("scripts_failed"), "coder_tokens": s.get("coder_tokens"),
        "reviewer_tokens": s.get("reviewer_tokens"), "seconds": s.get("seconds_total"),
        "script_seconds": s.get("script_seconds"), "scripts_timed_out": s.get("scripts_timed_out"),
        "max_context_used": s.get("max_context_used"),
        "error": error, "run_dir": os.path.relpath(run_dir, AGENTS) if run_dir else "",
    }


def newest_record(runs_dir):
    recs = sorted(glob.glob(os.path.join(runs_dir, "*", "record.json")))
    if not recs:
        return None, None
    with open(recs[-1], encoding="utf-8") as f:
        return json.load(f), os.path.dirname(recs[-1])


def run_item(item, repeat, out_dir, extra, timeout, task="som_iris", findings=False):
    runs_dir = os.path.join(out_dir, "runs", f"{item['id']}_r{repeat}")
    os.makedirs(runs_dir, exist_ok=True)
    cmd = [sys.executable, os.path.join(AGENTS, "step5_agent.py"), "--task", task,
           "--hypothesis", item["hypothesis"], "--runs-dir", runs_dir] + extra
    if not findings and "--no-findings" not in cmd:
        cmd.append("--no-findings")          # findings.md holds answers to some items
    with open(os.path.join(runs_dir, "console.txt"), "w", encoding="utf-8") as log:
        try:
            p = subprocess.run(cmd, cwd=AGENTS, stdout=log, stderr=subprocess.STDOUT,
                               timeout=timeout)
            error = "" if p.returncode == 0 else f"exit {p.returncode}"
        except subprocess.TimeoutExpired:
            error = f"timeout {timeout} s"
    rec, run_dir = newest_record(runs_dir)
    if rec is None and not error:
        error = "no record.json"
    return score(item, rec, repeat, run_dir, error)


def summarize(rows, the_set, out_dir, meta):
    n = len(rows)
    if not n:
        return "no runs"
    def pct(k):
        return f"{sum(r[k] for r in rows)}/{n} ({100 * sum(r[k] for r in rows) / n:.0f}%)"
    def mean(k):
        v = [r[k] for r in rows if isinstance(r[k], (int, float))]
        return round(sum(v) / len(v), 1) if v else "n/a"
    asked = [i for i in the_set["items"] if any(r["item"] == i["id"] for r in rows)]
    kinds = ("SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE")
    guess = max(kinds, key=lambda k: sum(k in i["accept"] for i in asked))
    fixed = sum(1 for r in rows if not r["correct_first"] and r["correct_final"])
    broke = sum(1 for r in rows if r["correct_first"] and not r["correct_final"])
    lines = [f"# Eval {meta['name']}  ({meta['started']})", "",
             f"Set: `{the_set['name']}`, {len(meta.get('items') or the_set['items'])} of "
             f"{len(the_set['items'])} items, "
             f"{meta['repeats']} repeat(s). Agent args: `{' '.join(meta['extra']) or '(defaults)'}`.",
             f"Coder prompt: {meta.get('coder_prompt')}, code: {meta.get('code_version')}. "
             f"Established findings shown to the coder: "
             f"{ {True: 'yes', False: 'no'}.get(meta.get('findings_shown'), 'not recorded') }.", "",
             "| Measure | Result |", "|---|---|",
             f"| Correct verdict before review | {pct('correct_first')} |",
             f"| Correct verdict after review | {pct('correct_final')} |",
             f"| Most precise verdict (best) | {pct('best_final')} |",
             f"| Without any work: always {guess} | {sum(guess in i['accept'] for i in asked)}/{len(asked)} |",
             f"| Review turned wrong into right | {fixed} |",
             f"| Review turned right into wrong | {broke} |",
             f"| Runs with a major review issue | {sum(1 for r in rows if (r['review_major'] or 0) > 0)} |",
             f"| Runs with errors | {sum(1 for r in rows if r['error'])} |",
             f"| Mean coder / reviewer tokens | {mean('coder_tokens')} / {mean('reviewer_tokens')} |",
             f"| Mean seconds per run | {mean('seconds')} |",
             f"| Wall-clock minutes (runs at once) | {meta.get('minutes', '?')} ({meta.get('jobs', 1)}) |",
             f"| Script timeouts / mean largest context | "
             f"{sum(r['scripts_timed_out'] or 0 for r in rows)} / {mean('max_context_used')} |", "",
             "| Item | Expected | Verdicts (first -> final) | Correct |", "|---|---|---|---|"]
    for item in the_set["items"]:
        rs = [r for r in rows if r["item"] == item["id"]]
        if not rs:
            continue
        v = ", ".join(f"{r['verdict_first']}->{r['verdict_final']}" if r["verdict_first"] != r["verdict_final"]
                      else str(r["verdict_final"]) for r in rs)
        lines.append(f"| {item['id']} | {item['best']} | {v} | "
                     f"{sum(r['correct_final'] for r in rs)}/{len(rs)} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def write_csv(rows, out_dir):
    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default=os.path.join(HERE, "hypotheses_v1.json"))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--only", default="", help="comma-separated item ids")
    ap.add_argument("--tag", default="", help="added to the output folder name")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per run")
    ap.add_argument("--jobs", type=int, default=1,
                    help="runs at the same time (the Qwen server has 4 slots)")
    ap.add_argument("--out", default=os.path.join(AGENTS, "results", "evals"))
    ap.add_argument("--with-findings", action="store_true",
                    help="show the coder the task's findings.md (it holds answers: scores too high)")
    ap.add_argument("--score-only", default=None, help="re-score an existing eval folder")
    args = ap.parse_args(argv)

    the_set = load_set(args.set)
    items = the_set["items"]
    if args.only:
        keep = set(args.only.split(","))
        items = [i for i in items if i["id"] in keep]

    if args.score_only:
        out_dir = args.score_only
        rows = []
        by_id = {i["id"]: i for i in the_set["items"]}
        for d in sorted(glob.glob(os.path.join(out_dir, "runs", "*_r*"))):
            item_id, rep = os.path.basename(d).rsplit("_r", 1)
            if item_id in by_id:
                rec, run_dir = newest_record(d)
                rows.append(score(by_id[item_id], rec, int(rep), run_dir,
                                  "" if rec else "no record.json"))
        meta_path = os.path.join(out_dir, "meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else \
            {"name": os.path.basename(out_dir), "started": "?", "repeats": "?", "extra": []}
        write_csv(rows, out_dir)
        print(summarize(rows, the_set, out_dir, meta))
        return

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{the_set['name']}_{stamp}" + (f"_{args.tag}" if args.tag else "")
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    meta = {"name": name, "started": stamp, "repeats": args.repeats, "extra": extra,
            "task": the_set.get("task", "som_iris"),
            "findings_shown": args.with_findings,
            "set": os.path.basename(args.set), "items": [i["id"] for i in items]}

    rows, t0 = [], time.time()
    work = [(rep, item) for rep in range(1, args.repeats + 1) for item in items]
    total = len(work)
    meta["jobs"] = args.jobs
    order = {(w[0], w[1]["id"]): i for i, w in enumerate(work)}

    def one(w):
        rep, item = w
        return run_item(item, rep, out_dir, extra, args.timeout, the_set.get("task", "som_iris"),
                        args.with_findings)

    def report(row):
        rows.append(row)
        rows.sort(key=lambda r: order[(r["repeat"], r["item"])])
        if "coder_prompt" not in meta:          # remember prompt and code version
            rec, _ = newest_record(os.path.join(out_dir, "runs", f"{row['item']}_r{row['repeat']}"))
            if rec:
                meta["coder_prompt"] = rec.get("coder_prompt")
                meta["code_version"] = rec.get("code_version")
        mark = "ok" if row["correct_final"] else "WRONG"
        print(f"[{len(rows)}/{total}] {row['item']} (repeat {row['repeat']}): "
              f"{row['verdict_first']} -> {row['verdict_final']} "
              f"(expected {row['expected_best']}) {mark}, {row['seconds']} s"
              + (f"  [{row['error']}]" if row["error"] else ""), flush=True)
        write_csv(rows, out_dir)               # save as we go

    if args.jobs <= 1:
        for w in work:
            report(one(w))
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        print(f"Running {total} runs, {args.jobs} at a time ...")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            try:
                for fut in as_completed([pool.submit(one, w) for w in work]):
                    report(fut.result())
            except KeyboardInterrupt:          # Ctrl+C: do not start the claims that still wait
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit(f"Stopped after {len(rows)} of {total} runs. They are in {out_dir}")
    meta["minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print()
    print(summarize(rows, the_set, out_dir, meta))
    print(f"Saved in: {out_dir}")


if __name__ == "__main__":
    main()
