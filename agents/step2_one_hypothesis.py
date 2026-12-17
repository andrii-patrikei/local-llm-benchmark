"""Step 2: one hypothesis -> one test -> one verdict.

  1. The researcher (Gemma, laptop) proposes ONE testable hypothesis about
     the benchmark SOM on iris.
  2. The coder (Qwen, PC) writes a Python script that tests it with som_lab.
  3. The script runs in its own folder under runs/, with a time limit.
  4. Everything is saved: hypothesis, code, output, verdict, tokens, timings.

Usage:
  python step2_one_hypothesis.py                       # default role
  python step2_one_hypothesis.py --role "skeptical statistician"
  python step2_one_hypothesis.py --dry-run             # no LLMs, tests the runner
  python step2_one_hypothesis.py --rag ../../indexes/som_stats   # with library search

Safety: the generated script runs as your user, inside its own run folder.
That is not a real sandbox. Read test.py in the run folder if in doubt, and
only run this on your own machines.
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# What every agent knows about the experiment ---------------------------------
SOM_CONTEXT = """\
Experiment: a Self-Organizing Map (SOM) trained on the iris data set
(150 samples, 3 species: setosa, versicolor, virginica; 4 features z-scored).

Baseline setup (from a verified benchmark run):
- 8 x 5 grid (40 nodes), weights start as random data rows (init="data")
- 10,000 steps, one random sample per step, Gaussian neighbourhood
- alpha decays exponentially 0.5 -> 0.01, sigma decays exponentially 3.0 -> 0.5
- seed 42

Baseline results (seed 42):
- quantisation error (QE, mean distance sample -> best node): 0.3706
- topographic error (TE, 1st and 2nd best node not neighbours): 0.0267
- nodes used: 35 of 40
- purity (share of samples matching their node's majority species): 0.9667

One training run takes about 0.3 seconds, so experiments with many seeds,
step counts, grid sizes or decay settings are cheap.
"""

SOM_LAB_API = """\
Module som_lab (already in the working folder, import it; do not rewrite it):

  load_iris() -> (X, Xz, y)          X raw (150x4), Xz z-scored, y species strings
  train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01),
            sigma=(3.0, 0.5), seed=42, record_every=0,
            init="data", init_scale=0.05) -> (W, info)
      W: (rows*cols, 4) weights; node k is at grid row k // cols, col k % cols
      init: starting weights. "data" = random data rows (the baseline),
            "uniform" = U(-init_scale, init_scale), "normal" = N(0, init_scale),
            "pca" = flat sheet on the first two principal components,
            or a NumPy array of shape (rows*cols, 4).
      The sample order depends only on seed, the same for every init.
      alpha and sigma are (start, end) of exponential decays.
      info["W0"]: starting weights, info["sample_idx"], info["bmus"]
      info["qe_trace"]: list of (step, QE) if record_every > 0
  schedule(t, steps, alpha, sigma) -> (a, s)   learning rate and radius at step t
  initial_weights(Xz, rows, cols, init, seed, init_scale=0.05) -> W0
  evaluate(Xz, W, y, rows, cols) -> dict(qe, te, nodes_used, nodes_total, purity)
  distances(Xz, W) -> (150, n_nodes) squared distances
  quantisation_error(d2), topographic_error(d2, cols), purity(d2, y)
  node_species(Xz, W, y) -> BMU node index for each sample
"""

RESEARCHER_SYSTEM = """\
You are a {role} on a small research team. You propose hypotheses; a separate
programmer will write code to test them, so you do not write code.

Propose exactly ONE hypothesis that:
- is about this SOM experiment and is surprising or useful if true,
- makes a concrete, measurable prediction (name the metric and a number or a
  direction, and how many seeds or settings to compare),
- can be tested in under 60 seconds of computation.

Reply with ONLY a JSON object, no other text:
{{"hypothesis": "...", "prediction": "...", "why": "one sentence"}}
"""

CODER_SYSTEM = """\
You are a careful scientific programmer. You test hypotheses with code.

Write ONE Python script that tests the hypothesis below.

Rules:
- Use only the Python standard library, NumPy and the som_lab module.
- Import som_lab; do not copy or rewrite the SOM code.
- Total run time under 60 seconds (one training run is about 0.3 s).
- Use fixed seeds. If the claim is general, check several seeds, not one.
- No plots, no files outside the current folder, no network, no installs.
- Print the numbers you base your decision on.
- The LAST line printed must be exactly:
  RESULT: {"verdict": "SUPPORTED" | "REJECTED" | "INCONCLUSIVE", "evidence": "<one sentence with the key numbers>", "numbers": {<the key numbers>}}
  (valid JSON after "RESULT: ")
- Decide the verdict from the numbers in the code, with the threshold stated
  in the hypothesis. If the hypothesis is too vague to test, test the most
  reasonable reading and say which reading you used in the evidence.

Reply with the script in one ```python code block. Keep any explanation short.
"""

# Canned answers for --dry-run (tests the runner without any LLM) -------------
DRY_HYPOTHESIS = {
    "hypothesis": "The baseline map is not converged: training 3x longer lowers QE.",
    "prediction": "With 30,000 steps instead of 10,000, QE is lower for at least 4 of 5 seeds (seeds 0-4).",
    "why": "QE was still falling at step 10,000 in the baseline run.",
}
DRY_CODE = '''\
import json
from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()
lower = 0
rows = []
for seed in range(5):
    W1, _ = train_som(Xz, steps=10_000, seed=seed)
    W3, _ = train_som(Xz, steps=30_000, seed=seed)
    q1 = evaluate(Xz, W1, y, 8, 5)["qe"]
    q3 = evaluate(Xz, W3, y, 8, 5)["qe"]
    lower += q3 < q1
    rows.append((seed, round(q1, 4), round(q3, 4)))
    print(f"seed {seed}: QE 10k = {q1:.4f}, QE 30k = {q3:.4f}")
verdict = "SUPPORTED" if lower >= 4 else "REJECTED"
print("RESULT: " + json.dumps({
    "verdict": verdict,
    "evidence": f"30k steps gave lower QE in {lower} of 5 seeds",
    "numbers": {"seeds_lower": int(lower), "runs": rows}}))
'''


RAG_HEADER = """\
Background passages from an offline library (Stack Exchange, docs), found by
meaning-based search. They may be partly irrelevant. If one helps, say which [n].
"""

# Each run searches the library from a different angle, so the researcher does
# not always read the same 4 posts. The angle is logged in record.json.
RESEARCH_ANGLES = [
    "self-organizing map size: how many nodes for a small dataset",
    "learning rate and neighbourhood radius decay schedule in SOM training",
    "initialization of self-organizing map weights: random vs PCA",
    "topographic error and topology preservation in Kohonen maps",
    "feature scaling and standardization before clustering",
    "cluster purity and separating overlapping classes like versicolor and virginica",
    "stability of clustering results across random seeds",
    "quantization error versus number of prototypes",
]


def retrieve(rag, query, k):
    """Search the index; returns (prompt_block, hits_for_the_log)."""
    from rag.index import format_hits
    index, embedder = rag
    hits = index.search(embedder.embed_query(query), k=k)
    block = RAG_HEADER + "\n" + format_hits(hits)
    log = [{"title": h["title"], "zim": h["zim"], "path": h["path"],
            "score": h["score"]} for h in hits]
    return block, log


def tested_so_far(runs_dir, limit=25):
    """Hypotheses from earlier real runs (newest first), so the researcher can avoid repeats."""
    import glob
    out = []
    for f in sorted(glob.glob(os.path.join(runs_dir, "*", "record.json")), reverse=True):
        try:
            with open(f, encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        h = (rec.get("hypothesis") or {}).get("hypothesis")
        if h and not rec.get("dry_run"):
            v = (rec.get("result") or {}).get("verdict", "no result")
            out.append(f"- {h} [{v}]")
        if len(out) >= limit:
            break
    return out


# Helpers ----------------------------------------------------------------------
def extract_json(text):
    """First {...} object in the text, parsed. None if there is none."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def extract_code(text):
    """Contents of the last ```python block (or any ``` block)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1].strip() + "\n" if blocks else None


def parse_result(stdout):
    """The RESULT: {...} line printed by the test script."""
    for line in reversed(stdout.strip().splitlines()):
        if line.startswith("RESULT:"):
            try:
                return json.loads(line[len("RESULT:"):].strip())
            except json.JSONDecodeError:
                return {"verdict": "BAD_RESULT_LINE", "raw": line}
    return None


def slugify(text, n=40):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return s[:n].rstrip("-") or "run"


def run_script(run_dir, code, timeout):
    """Write test.py into run_dir and run it there. Returns a result dict."""
    with open(os.path.join(run_dir, "test.py"), "w", encoding="utf-8") as f:
        f.write(code)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    start = time.time()
    try:
        p = subprocess.run([sys.executable, "test.py"], cwd=run_dir, env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        out, err, code_ = p.stdout, p.stderr, p.returncode
        timed_out = False
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = f"TIMEOUT after {timeout} s"
        code_, timed_out = None, True
    secs = round(time.time() - start, 2)
    for name, text in (("stdout.txt", out), ("stderr.txt", err)):
        with open(os.path.join(run_dir, name), "w", encoding="utf-8") as f:
            f.write(text)
    return {"returncode": code_, "timed_out": timed_out, "seconds": secs,
            "stdout": out, "stderr": err}


def propose_hypothesis(researcher, role, record, runs_dir, rag=None, rag_k=4,
                       fresh=False):
    """Ask the researcher for ONE hypothesis. Logs into record; returns dict or None."""
    user_msg = SOM_CONTEXT
    if not fresh:
        seen = tested_so_far(runs_dir)
        record["shown_earlier_hypotheses"] = len(seen)
        if seen:
            user_msg += ("\nAlready tested by the team (do NOT propose these again; "
                         "pick a different question):\n" + "\n".join(seen) + "\n")
            print(f"[memory] researcher sees {len(seen)} earlier hypotheses")
    if rag:
        import random
        angle = random.choice(RESEARCH_ANGLES)
        record["rag_angle"] = angle
        print(f"[rag] search angle: {angle}")
        block, record["rag_researcher"] = retrieve(rag, angle, rag_k)
        user_msg += "\n" + block
        print("[rag] researcher got: " + "; ".join(
            h["title"][:50] for h in record["rag_researcher"]))
    print(f"[researcher] {role} is thinking ...")
    r = researcher.chat(RESEARCHER_SYSTEM.format(role=role), user_msg, max_tokens=2048)
    hyp = extract_json(r["answer"])
    record["researcher"] = {"model": researcher.model, **r}
    if not hyp or "hypothesis" not in hyp:
        print("Researcher did not return usable JSON. Raw answer:\n", r["answer"][:2000])
        if r["thinking"] and not r["answer"]:
            print("(It only produced thinking. Try more max_tokens or thinking off.)")
        return None
    return hyp


# Main -------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", default="curious data scientist",
                    help="researcher persona, e.g. 'skeptical statistician'")
    ap.add_argument("--dry-run", action="store_true",
                    help="use canned answers instead of the LLMs")
    ap.add_argument("--timeout", type=int, default=120, help="seconds for test.py")
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--rag", default=None,
                    help="index folder: give both agents library passages")
    ap.add_argument("--rag-k", type=int, default=4, help="passages per agent")
    ap.add_argument("--fresh", action="store_true",
                    help="do not show the researcher earlier hypotheses")
    args = ap.parse_args()

    record = {"step": 3 if args.rag else 2, "role": args.role, "dry_run": args.dry_run,
              "rag_index": args.rag,
              "started": dt.datetime.now().isoformat(timespec="seconds")}

    rag = None
    if args.rag:
        from llm import load_config
        from rag.index import Index, embedder_from_config
        rag = (Index(args.rag), embedder_from_config(load_config()))
        print(f"[rag] {len(rag[0].chunks)} chunks loaded from {args.rag}")

    # 1. Researcher -------------------------------------------------------------
    if args.dry_run:
        hyp = DRY_HYPOTHESIS
        record["researcher"] = {"model": "dry-run"}
    else:
        from llm import load_config, build_models
        researcher, coder = build_models(load_config())
        hyp = propose_hypothesis(researcher, args.role, record, args.runs_dir,
                                 rag=rag, rag_k=args.rag_k, fresh=args.fresh)
    record["hypothesis"] = hyp

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.runs_dir, f"{run_id}_{slugify(hyp['hypothesis'] if hyp else 'no-hypothesis')}")
    os.makedirs(run_dir, exist_ok=True)

    if hyp:
        print(f"\nHYPOTHESIS: {hyp['hypothesis']}")
        print(f"PREDICTION: {hyp.get('prediction', '')}\n")

        # 2. Coder --------------------------------------------------------------
        if args.dry_run:
            code = DRY_CODE
            record["coder"] = {"model": "dry-run"}
        else:
            print("[coder] writing the test ...")
            task = (f"{SOM_LAB_API}\n{SOM_CONTEXT}\nHypothesis to test:\n"
                    f"{json.dumps(hyp, indent=2)}")
            if rag:
                block, record["rag_coder"] = retrieve(
                    rag, hyp["hypothesis"] + " " + hyp.get("prediction", ""), args.rag_k)
                task += "\n\n" + block
                print("[rag] coder got: " + "; ".join(
                    h["title"][:50] for h in record["rag_coder"]))
            c = coder.chat(CODER_SYSTEM, task, max_tokens=16384)
            code = extract_code(c["answer"])
            record["coder"] = {"model": coder.model, **c}
            print(f"[coder] {c['completion_tokens']} tokens in {c['seconds']} s "
                  f"({c['tokens_per_s']} t/s)")
            if not code:
                print("Coder returned no code block. Raw answer:\n", c["answer"][:2000])

        # 3. Run ----------------------------------------------------------------
        if code:
            shutil.copy(os.path.join(HERE, "som_lab.py"), run_dir)
            shutil.copy(os.path.join(HERE, "data", "iris.csv"), run_dir)
            print("[runner] running test.py ...")
            res = run_script(run_dir, code, args.timeout)
            record["run"] = {k: v for k, v in res.items() if k not in ("stdout", "stderr")}
            record["result"] = parse_result(res["stdout"])
            print(res["stdout"][-3000:])
            if res["stderr"].strip():
                print("--- stderr ---\n" + res["stderr"][-2000:])

    # 4. Save -------------------------------------------------------------------
    record["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(run_dir, "record.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    verdict = (record.get("result") or {}).get("verdict", "NO RESULT")
    print("=" * 60)
    print(f"VERDICT: {verdict}")
    if record.get("result"):
        print(f"EVIDENCE: {record['result'].get('evidence', '')}")
    print(f"Saved in: {run_dir}")


if __name__ == "__main__":
    main()
