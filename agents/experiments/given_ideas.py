"""Ideas of a large model, built by the local Qwen: which part of the work needs the large model?

On Dec 22, 2026 Haiku, Sonnet and Opus took the place of Qwen in the loop of step 10 (cloud_ideas/report.md). The ideas of Opus were
by far the best. Sonnet and Haiku then built the first four of them from the text alone. Here the local Qwen does it: with the agent,
the scorer, the limits and the fresh seeds of step 10, and for every idea with the method that Opus had at that moment.

If Qwen keeps them, a large model is only needed for a few pages of ideas, and all building and testing can stay on the PC.

  python experiments/given_ideas.py                 # three tries per idea, about 30 minutes, needs Qwen on port 8081
  python experiments/given_ideas.py --repeats 1     # one try per idea

Ctrl+C ends it. Finished tries are saved in cloud_ideas/qwen_builds.jsonl, and the next start goes on from there.
At the end cloud_ideas/comparison.md is written again, with Qwen in the table of the builders.
"""
import argparse
import datetime as dt
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
import machine  # noqa: E402
import sandbox  # noqa: E402
import step10_improve as s10  # noqa: E402
from step5_agent import code_version  # noqa: E402

DATA = os.path.join(HERE, "cloud_ideas")
RULES = {"max_steps": 14, "scores": 3, "timeout": 120, "max_context": 60000, "fresh_seeds": 5, "max_fresh": 20, "z": 3}       # as in step 10


def read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()] if path.endswith("l") else json.load(f)


def one(idea, n, coder, judge, folder, args, task, mode):
    """Qwen builds one idea once. The rules are those of step 10."""
    t0, d = time.time(), os.path.join(folder, f"idea_{idea['id']}_{n}")
    os.makedirs(d)
    with open(os.path.join(DATA, idea["base"]), encoding="utf-8") as f:
        base = {"code": f.read(), "name": idea["base"]}
    try:
        res = s10.build(coder, idea, base, judge, d, args, task, mode)
    except Exception as e:                                      # one broken try must not end the others
        res = {"versions": [], "summary": f"run failed: {str(e)[:300]}", "tokens": 0}
    good, start = [v for v in res["versions"] if v["result"]["ok"]], judge.run(base["code"], s10.SEARCH_SEEDS)["mean"]
    top = max(good, key=lambda v: v["result"]["mean"], default=None)
    fresh = s10.fresh_test(judge, top["code"], base["code"], idea["id"], args.fresh_seeds, args.max_fresh, args.z) if top and top["result"]["mean"] > start else None
    return {"id": idea["id"], "title": idea["title"], "try": n, "by": "qwen", "date": dt.datetime.now().isoformat(timespec="seconds"), "looks": len(res["versions"]),
            "search": round(top["result"]["mean"], 5) if top else None, "search_best": round(start, 5), "fresh": fresh,
            "kept": bool(fresh) and fresh["diff"] > args.z * fresh["se"], "summary": res["summary"], "tokens": res["tokens"],
            "minutes": round((time.time() - t0) / 60, 1), "code": top["code"] if top else "", **code_version()}


def cell(rows):
    """'+1.19 kept' for one build, '+1.19 kept, not better, +0.60' for several."""
    return ", ".join("nothing that runs" if r["search"] is None else "not better" if not r["fresh"] else f"{100 * r['fresh']['diff']:+.2f}{' kept' if r['kept'] else ''}" for r in rows) or "-"


def gain(r):
    return 100 * r["fresh"]["diff"] if r["fresh"] else 0.0       # 0: already worse on the search seeds, or nothing that runs


def together(ideas, rows, best=False):
    """The gain of all ideas added up: the mean of the tries, or of each idea the try with the best search score (that choice does not see the fresh seeds)."""
    tries = [[r for r in rows if r["id"] == i["id"]] for i in ideas]
    return sum(gain(max(t, key=lambda r: r["search"] or 0)) if best else sum(map(gain, t)) / len(t) for t in tries if t)


def report(ideas, rows):
    by = [("Opus", "opus"), ("Sonnet", "sonnet"), ("Haiku", "haiku"), ("Qwen on the PC", "qwen")]
    L = ["# Four ideas of Opus, built by four models", "",
         "Gain in points on fresh seeds against the method that Opus had at that moment (54 children, five feature sets). "
         "\"kept\": more than three standard errors. \"not better\": already worse on the search seeds.", "",
         "| Idea | " + " | ".join(f"built by {n}" for n, _ in by) + " |", "|---|" + "---|" * len(by)]
    L += [f"| {i['title']} | " + " | ".join(cell([r for r in rows if r["id"] == i["id"] and r["by"] == b]) for _, b in by) + " |" for i in ideas]
    L.append("| Together, mean of the tries | " + " | ".join(f"{together(ideas, r):+.1f}" if (r := [x for x in rows if x["by"] == b]) else "-" for _, b in by) + " |")
    mine = [r for r in rows if r["by"] == "qwen"]
    if len(mine) > len(ideas):
        L.append("| Together, the try with the best search score | | | | " + f"{together(ideas, mine, best=True):+.1f} |")
    if mine:
        L += ["", f"Qwen: {sum(r['kept'] for r in mine)} of {len(mine)} tries kept, {sum(bool(r['fresh']) and r['fresh']['diff'] > 2 * r['fresh']['se'] for r in mine)} better by more than two standard "
              f"errors, {sum(r['minutes'] for r in mine) / len(mine):.0f} minutes and {sum(r['tokens'] for r in mine) // len(mine):,} tokens per try."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--sandbox", choices=["auto", "bwrap", "none"], default="auto")
    ap.add_argument("--judge-threads", type=int, default=max(2, (os.cpu_count() or 4) // 4))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "runs", "given_ideas"))
    ap.add_argument("--report", action="store_true", help="only write the table again")
    args = ap.parse_args()
    vars(args).update(RULES)
    ideas, path = read(os.path.join(DATA, "four_ideas.json")), os.path.join(DATA, "qwen_builds.jsonl")
    others, done = read(os.path.join(DATA, "builds.jsonl")), read(path)
    todo = [(i, n) for n in range(1, args.repeats + 1) for i in ideas if not any(r["id"] == i["id"] and r["try"] == n for r in done)]
    if todo and not args.report:
        from llm import load_config
        from step6_ideas import make_model
        from tasks import load_task
        mode, note = sandbox.resolve_mode(args.sandbox, hide=[os.path.dirname(HERE)])            # Qwen must not find the programs of Opus
        coder = make_model(load_config(), "coder", None)
        if "error" in coder.server_info():
            raise SystemExit("Cannot reach Qwen (port 8081). Start it with ~/LLMs/servers/start_qwen.sh")
        folder = os.path.join(args.out, dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
        os.makedirs(folder)
        args.data = s10.write_data(folder)
        judge, lock = s10.Judge(os.path.join(folder, "judge"), mode, args.judge_threads, 900), threading.Lock()
        print(f"[sandbox] {note}\n{len(todo)} tries to do, {len(done)} done before", flush=True)

        def work(job):
            r = one(*job, coder, judge, folder, args, load_task(s10.TASK), mode)
            if r["summary"].startswith("run failed"):
                print(f"{r['title']}, try {r['try']}: {r['summary']}", flush=True)
                return
            with lock:
                with open(path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                done.append(r)
            print(f"{r['title']}, try {r['try']}: {cell([r])}, {r['minutes']} minutes", flush=True)
        try:
            with machine.Watch(every=10, warn_at=92) as watch, ThreadPoolExecutor(args.agents) as pool:
                list(pool.map(work, todo))
            print(watch.text())
        except KeyboardInterrupt:
            print("\nStopped. Finished tries are saved.", flush=True)
            sandbox.stop_all()
            os._exit(130)
    print("\n" + report(ideas, others + done))
    if os.path.exists(os.path.join(DATA, "compare.py")):        # the page with all models gets the new builds, too
        from experiments.cloud_ideas import compare
        compare.main(show=False)
        print("Also in experiments/cloud_ideas/comparison.md. Save it: git add experiments && git commit -m 'Qwen builds the ideas of Opus' && git push")


if __name__ == "__main__":
    main()
