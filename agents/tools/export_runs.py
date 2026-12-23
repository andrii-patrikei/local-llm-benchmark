"""Copy the evidence of finished runs into results/, small enough for git.

runs/ is not in git, so until now most findings of Dec 20 and 21 had no trace in the
repository: their batches, ideas and scout reports exist once, on the PC's disk. This
script copies the parts a reader needs to check a claim, and leaves out the bulk:

  runs/batch/<time>/        -> results/batches/<time>/   summary.md, results.csv, and per run
                               verdict.json (hypothesis, verdict, review, tokens, versions)
                               and the scripts with their outputs
  runs/ideas/<name>/        -> results/ideas/<name>/     summary.md, ideas.csv, queue.json
  runs/scout/<name>/        -> results/scout/<name>/     report.md
  runs/checker_test/<name>/ -> results/checker_test/     summary.md, predictions.jsonl
  runs/improve/<time>/      -> results/improve_runs/     summary.md, proposals.jsonl, and per
                               idea the versions that were scored; the transcript only if the
                               idea beat the best method on the search seeds
  runs/roles/<time>_<test>/ -> results/roles/            summary.md and every idea or guess
  results/evals/<name>/runs -> results/evals/<name>/wrong/  verdict and scripts of the wrong answers,
                               the transcript if there was no verdict (the folder runs/ of an
                               eval is not in git either)

Private addresses (100.64.0.0/10, Tailscale) and home folders are replaced. Passages of
papers and books are never copied: ideas.jsonl and scout.json stay where they are.

  python tools/export_runs.py            # show what would be copied, and how much
  python tools/export_runs.py --write    # copy
Then: git add agents/results && git commit -m "Evidence of the agent runs"
"""
import argparse
import csv
import glob
import json
import os
import re

AGENTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_FILE = 60_000                               # longer texts are cut in the middle
CLEAN = [(re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"), "100.x.x.x"),
         (re.compile(r"/home/[A-Za-z0-9_.-]+"), "~"), (re.compile(r"[A-Z]:\\{1,2}Users\\{1,2}[^\\\s\"']+"), "~")]


def clean(text, whole=False):
    for pat, new in CLEAN:
        text = pat.sub(new, text)
    if len(text) > MAX_FILE and not whole:
        text = text[:MAX_FILE // 2] + f"\n... [{len(text) - MAX_FILE} characters cut by export_runs.py] ...\n" + text[-MAX_FILE // 2:]
    return text


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def verdict(path):
    """The part of record.json that a reader needs."""
    r = json.loads(read(path))
    server = (r.get("coder") or {}).get("server") or {}
    keep = {k: r.get(k) for k in ("task", "hypothesis", "result", "first_verdict", "review", "review_after_fix", "summary",
                                  "coder_prompt", "coder_prompt_sha", "findings_shown", "rag_index", "code_version", "started", "finished")}
    keep["model"] = {"file": os.path.basename(str(server.get("model_path") or "")), "build": server.get("build_info"), "context": server.get("n_ctx")}
    return json.dumps(keep, indent=1, ensure_ascii=False) + "\n"


def plan(runs, evals=None):
    """{target path: text} for everything worth keeping."""
    out = {}

    def take(src, dst, how=read):
        if os.path.exists(src):
            out[dst] = clean(how(src), whole=dst.endswith(".jsonl"))      # half a data file is of no use

    def one_run(run, t):
        take(os.path.join(run, "record.json"), f"{t}/verdict.json", verdict)
        for f in sorted(glob.glob(os.path.join(run, "scripts", "step*"))):
            take(f, f"{t}/scripts/{os.path.basename(f)}")
    for d in sorted(glob.glob(os.path.join(runs, "batch", "*", ""))):
        name = "batches/" + os.path.basename(d.rstrip(os.sep))
        for f in ("summary.md", "results.csv"):
            take(d + f, f"{name}/{f}")
        for rec in sorted(glob.glob(d + "**/record.json", recursive=True)):
            run = os.path.dirname(rec)
            one_run(run, f"{name}/{os.path.relpath(run, d).replace(os.sep, '/')[:90]}")
    for table in sorted(glob.glob(os.path.join(evals or "", "*", "results.csv"))) if evals else []:
        d = os.path.dirname(table)
        with open(table, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("correct_final") != "0":
                    continue
                name = f"{r['item']}_r{r['repeat']}"
                if r.get("run_dir"):
                    run = os.path.join(d, *r["run_dir"].replace("\\", "/").split("/")[-3:])
                    one_run(run, f"evals/{os.path.basename(d)}/wrong/{name}")
                if not r.get("verdict_final"):                        # out of time, or lost: only the transcript shows how
                    for t in sorted(glob.glob(os.path.join(d, "runs", name, "*", "transcript.md"))):
                        take(t, f"evals/{os.path.basename(d)}/wrong/{name}/transcript.md")
    for kind, files in (("ideas", ("summary.md", "ideas.csv", "queue.json")), ("scout", ("report.md",)),
                        ("checker_test", ("summary.md", "predictions.jsonl")), ("roles", ("summary.md", "ideas.md", "ideas.jsonl", "ratings.jsonl"))):
        for d in sorted(glob.glob(os.path.join(runs, kind, "*", ""))):
            for f in files:
                take(d + f, f"{kind}/{os.path.basename(d.rstrip(os.sep))}/{f}")
        for f in sorted(glob.glob(os.path.join(runs, kind, "*.md"))):
            take(f, f"{kind}/{os.path.basename(f)}")
    for d in sorted(glob.glob(os.path.join(runs, "improve", "2*", ""))):
        name = "improve_runs/" + os.path.basename(d.rstrip(os.sep))
        for f in ("summary.md", "proposals.jsonl"):
            take(d + f, f"{name}/{f}")
        for f in sorted(glob.glob(d + "idea_*/transcript.md") + glob.glob(d + "idea_*/cluster_*.py")):
            result = os.path.join(os.path.dirname(f), "result.json")
            if f.endswith(".py") or not os.path.exists(result) or json.loads(read(result)).get("fresh"):
                take(f, f"{name}/{os.path.relpath(f, d).replace(os.sep, '/')}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=os.path.join(AGENTS, "runs"))
    ap.add_argument("--out", default=os.path.join(AGENTS, "results"))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    files = plan(a.runs, os.path.join(a.out, "evals"))
    new = {p: t for p, t in files.items() if not os.path.exists(os.path.join(a.out, p)) or read(os.path.join(a.out, p)) != t}
    by = {}
    for p, t in new.items():
        k = "/".join(p.split("/")[:2])
        by[k] = (by.get(k, (0, 0))[0] + 1, by.get(k, (0, 0))[1] + len(t.encode()))
    for k, (n, size) in sorted(by.items()):
        print(f"{size / 1024:8.0f} KB  {n:4d} files  {k}")
    print(f"{sum(s for _, s in by.values()) / 1e6:.1f} MB in {len(new)} new or changed files ({len(files) - len(new)} are already there)")
    if not a.write:
        return print("Nothing copied. Add --write to copy.")
    for p, t in new.items():
        path = os.path.join(a.out, p)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(t)
    print(f"Copied to {a.out}")


if __name__ == "__main__":
    main()
