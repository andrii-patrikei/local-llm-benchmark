"""Test the reviewer on verdicts with known mistakes.

Each case in evals/reviewer_cases/ has real scripts and outputs and two verdicts:
  clean    correct; a good reviewer finds no major issue
  planted  one planted mistake; a good reviewer flags it as major
Scores: caught (planted verdict got a major issue), right_issue (that issue names the
mistake, by keywords), false_alarm (clean verdict got a major issue).

Usage (on the PC, Qwen server running):
  python evals/run_reviewer_eval.py
  python evals/run_reviewer_eval.py --repeats 3
  python evals/run_reviewer_eval.py --review-prompt prompts/reviewer_v1.md --tag v1
(Rebuild the cases with: python evals/build_reviewer_cases.py)
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path.insert(0, AGENTS)

FIELDS = ["case", "kind", "repeat", "status", "n_issues", "n_major", "caught", "right_issue",
          "false_alarm", "issues", "tokens", "seconds"]


def score_review(case, kind, rev):
    issues = rev.get("issues") or []
    majors = [i for i in issues if i.get("severity") == "major"]
    text = " ".join(f"{i.get('claim', '')} {i.get('problem', '')} {i.get('evidence', '')}"
                    for i in majors).lower()
    hit = any(k.lower() in text for k in case["keywords"])
    return {"status": rev.get("status"), "n_issues": len(issues), "n_major": len(majors),
            "caught": int(kind == "planted" and bool(majors)),
            "right_issue": int(kind == "planted" and bool(majors) and hit),
            "false_alarm": int(kind == "clean" and bool(majors)),
            "issues": " || ".join(f"[{i.get('severity')}] {i.get('problem', '')}"[:300] for i in issues)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=os.path.join(HERE, "reviewer_cases"))
    ap.add_argument("--review-prompt", default=os.path.join(AGENTS, "prompts", "reviewer_v3.md"))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(AGENTS, "results", "evals"))
    args = ap.parse_args()

    from llm import load_config, build_models
    from step5_agent import review
    _, coder = build_models(load_config())

    cases = []
    for f in sorted(glob.glob(os.path.join(args.cases, "*", "case.json"))):
        with open(f, encoding="utf-8") as fh:
            c = json.load(fh)
        c["dir"] = os.path.dirname(f)
        if not args.only or c["id"] in args.only.split(","):
            cases.append(c)
    if not cases:
        raise SystemExit("No cases found. Build them: python evals/build_reviewer_cases.py")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"reviewer_{stamp}" + (f"_{args.tag}" if args.tag else "")
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    total = len(cases) * 2 * args.repeats
    for rep in range(1, args.repeats + 1):
        for c in cases:
            for kind in ("clean", "planted"):
                with tempfile.TemporaryDirectory() as tmp:
                    shutil.copytree(os.path.join(c["dir"], "scripts"), os.path.join(tmp, "scripts"))
                    print(f"[{len(rows) + 1}/{total}] {c['id']} {kind}:", end=" ")
                    with open(os.path.join(out_dir, f"{c['id']}_{kind}_r{rep}.md"), "w",
                              encoding="utf-8") as log_f:
                        rev, cost = review(coder, {"hypothesis": c["hypothesis"], "prediction": ""},
                                           c[kind], tmp, args.review_prompt,
                                           lambda t: log_f.write(t + "\n"))
                row = {"case": c["id"], "kind": kind, "repeat": rep,
                       **score_review(c, kind, rev),
                       "tokens": cost["completion_tokens"], "seconds": cost["seconds"]}
                rows.append(row)
                verdict = ("CAUGHT" + ("" if row["right_issue"] else " (other issue)") if row["caught"]
                           else "missed") if kind == "planted" else \
                          ("FALSE ALARM" if row["false_alarm"] else "ok")
                print(f"   => {verdict}")
                with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    w.writeheader()
                    w.writerows(rows)

    planted = [r for r in rows if r["kind"] == "planted"]
    clean = [r for r in rows if r["kind"] == "clean"]
    lines = [f"# Reviewer eval {name}", "",
             f"Prompt: `{os.path.basename(args.review_prompt)}`, {len(cases)} cases, "
             f"{args.repeats} repeat(s).", "",
             "| Measure | Result |", "|---|---|",
             f"| Planted mistakes caught (major issue) | {sum(r['caught'] for r in planted)}/{len(planted)} |",
             f"| ... and the issue names the mistake | {sum(r['right_issue'] for r in planted)}/{len(planted)} |",
             f"| False alarms on clean verdicts | {sum(r['false_alarm'] for r in clean)}/{len(clean)} |",
             f"| Mean tokens / seconds per review | "
             f"{round(sum(r['tokens'] for r in rows) / len(rows))} / "
             f"{round(sum(r['seconds'] for r in rows) / len(rows), 1)} |", "",
             "| Case | Planted mistake | Caught | Clean: false alarm |", "|---|---|---|---|"]
    for c in cases:
        p = [r for r in planted if r["case"] == c["id"]]
        k = [r for r in clean if r["case"] == c["id"]]
        lines.append(f"| {c['id']} | {c['mistake']} | {sum(r['caught'] for r in p)}/{len(p)} | "
                     f"{sum(r['false_alarm'] for r in k)}/{len(k)} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text + f"Saved in: {out_dir}")


if __name__ == "__main__":
    main()
