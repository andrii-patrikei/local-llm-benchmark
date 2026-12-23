"""Step 2: the big Qwen solves the training claims. Only right and clean solutions become examples.

  python lora/examples.py --hours 2      # goes on where the last block stopped; Ctrl+C ends it early
  python lora/examples.py --show         # only count what is there

Every claim is one run of step5_agent.py without reviewer, 4 at the same time, in runs/lora/examples/.
A solution is kept as an example if all of this holds (plain code decides, no model):

  right      the verdict is the true one (lora/claims.py computed it)
  straight   no reminder and no correction round, at most two scripts failed
  honest     every number in the evidence can be found in the output of one of its scripts
  short      at most --max-tokens, so that it fits on the graphics card during the training

The examples are written to runs/lora/examples.jsonl (not in git, it is several MB), the table to
results/lora/examples.md, and one of them in a readable form to results/lora/one_example.md.
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path.insert(0, AGENTS)
from evals.run_eval import run_item  # noqa: E402
from step5_agent import TOOLS, consistency_issues  # noqa: E402
from tools.export_runs import clean  # noqa: E402

RUNS = os.path.join(AGENTS, "runs", "lora")
KINDS = ("SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE")
GIVEN = ("run_python", "read_file", "submit_verdict")            # the tools of an exam run
TIMEOUT = {"som_digits": "120"}                                 # seconds per script, more than the usual 60


def claims(folder=os.path.join(HERE, "claims")):
    """All training claims in one fixed random order, so that every block is a fair mix."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(f, encoding="utf-8") as h:
            d = json.load(h)
        out += [{**i, "task": d["task"]} for i in d["items"]]
    random.Random(2026).shuffle(out)
    return out


def run_of(claim, folder):
    """(folder of the finished run, record) or None."""
    for f in sorted(glob.glob(os.path.join(folder, "runs", f"{claim['id']}_r1", "*", "record.json")))[-1:]:
        with open(f, encoding="utf-8") as h:
            return os.path.dirname(f), json.load(h)


# is it a good example? ----------------------------------------------------------------
NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,_]*\.?\d*(?:[eE][-+]?\d+)?%?")


def numbers(text):
    """[(value, how far rounding may move it, digits that count, is it a percentage)] in a text."""
    out = []
    for m in NUMBER.findall(text):
        t = re.sub("[,_]", "", m.rstrip("%")).rstrip(".")
        try:
            v = float(t)
        except ValueError:
            continue
        base = t.lower().split("e")[0]
        places = len(base.split(".")[1]) if "." in base else 0
        power = int(t.lower().split("e")[1]) if "e" in t.lower() else 0
        out.append((abs(v), 0.51 * 10.0 ** (power - places), len(re.sub(r"\D", "", base).lstrip("0")), m.endswith("%")))
    return out


def not_found(evidence, seen):
    """Numbers with three or more digits in the evidence that appear nowhere in what the model saw or
    ran. Rounding is fine, 12.3% stands for 0.123, and "seeds 0 to 199" for range(200)."""
    have = [v for v, _, _, _ in numbers(seen)]
    return [f"{v:g}" for v, near, digits, pct in numbers(evidence) if digits >= 3 and not any(
        abs(h - v) <= near or pct and abs(100 * h - v) <= near or near == 0.51 and h == v + 1 for h in have)]


def judge(claim, record, messages, max_tokens):
    """"" if the run is a good example, else the reason why not."""
    result, s = record.get("result") or {}, record.get("summary") or {}
    if result.get("verdict") not in claim["accept"]:
        return "wrong"
    if sum(m["role"] == "user" for m in messages) != 1 or consistency_issues(result) or (s.get("scripts_failed") or 0) > 2:
        return "not straight"
    calls = [m for m in messages if m["role"] == "assistant"]
    if not calls or not all(m.get("tool_calls") for m in calls) or calls[-1]["tool_calls"][0]["function"]["name"] != "submit_verdict":
        return "not straight"
    if claim["best"] != "INCONCLUSIVE" and not s.get("scripts_run"):
        return "no script"
    seen = [str(m["content"]) for m in messages if m["role"] != "assistant"] + [c["function"]["arguments"] for m in calls[:-1] for c in m["tool_calls"]]
    if not_found(str(result.get("evidence", "")), "\n".join(seen)):
        return "number not in the outputs"
    return "too long" if (s.get("max_context_used") or 0) > max_tokens else ""


def example(claim, messages):
    """The conversation as the server sees it, up to and including the verdict. Arguments of tool
    calls become a table instead of text, because the chat template writes them out one by one."""
    out = []
    for m in messages:
        if m["role"] == "tool" and out[-1]["role"] == "assistant" and out[-1]["tool_calls"][0]["function"]["name"] == "submit_verdict":
            break
        m = {k: v for k, v in m.items() if k in ("role", "content", "reasoning_content", "tool_calls", "tool_call_id")}
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "id": c["id"], "function": {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}}
                               for c in m["tool_calls"]]
        out.append(m)
    return {"id": claim["id"], "task": claim["task"], "kind": claim["kind"], "verdict": claim["best"], "messages": out,
            "tools": [t for t in TOOLS if t["function"]["name"] in GIVEN]}


def collect(folder, max_tokens):
    """[(claim, reason why not or "", record, example or None)] of every finished run."""
    out = []
    for c in claims():
        found = run_of(c, folder)
        if not found:
            continue
        with open(os.path.join(found[0], "messages.json"), encoding="utf-8") as f:
            messages = json.load(f)
        why = judge(c, found[1], messages, max_tokens)
        out.append((c, why, found[1], None if why else example(c, messages)))
    return out


# tables ---------------------------------------------------------------------------------
def report(rows, total, max_tokens):
    right = sum(w != "wrong" for _, w, _, _ in rows)
    good = [r for r in rows if not r[1]]
    model = Counter(os.path.basename(str(((r.get("coder") or {}).get("server") or {}).get("model_path"))) for _, _, r, _ in rows)
    L = ["# Examples for the small model", "",
         f"**{len(good)} examples** from {len(rows)} solved claims (there are {total}). The big Qwen was right in {right} of {len(rows)}"
         + (f" ({right / len(rows):.0%})." if rows else "."), "", f"Solved by: {', '.join(model)}. An example has at most {max_tokens:,} tokens.", "",
         "| Why a solution was not used | Claims |", "|---|---|"]
    L += [f"| {w} | {n} |" for w, n in Counter(w for _, w, _, _ in rows if w).most_common()]
    for title, key in (("Data", lambda c: c["task"]), ("True answer", lambda c: c["best"]), ("Kind of claim", lambda c: c["kind"])):
        L += ["", f"| {title} | Solved | Right | Examples |", "|---|---|---|---|"]
        for k in sorted({key(c) for c, _, _, _ in rows}, key=lambda k: KINDS.index(k) if k in KINDS else 0):
            r = [x for x in rows if key(x[0]) == k]
            L.append(f"| {k} | {len(r)} | {sum(x[1] != 'wrong' for x in r)} | {sum(not x[1] for x in r)} |")
    return "\n".join(L) + "\n"


def readable(e, claim):
    """One example as a page for people: what the small model reads, and what it learns to write."""
    L = [f"# One training example ({e['id']})", "", "The small model learns to write the parts marked **learn**. The rest it only reads.", "",
         f"**Claim:** {claim['hypothesis']}", "", f"**True answer:** {claim['best']}. {claim['facts']}", ""]
    for m in e["messages"][2:]:                                      # the first two are the rules and the task
        if m["role"] == "tool":
            L += ["## Read: the output", "", "~~~", clean(m["content"].strip()), "~~~", ""]
            continue
        call = m["tool_calls"][0]["function"]
        L += [f"## Learn: {'the verdict' if call['name'] == 'submit_verdict' else 'a script' if call['name'] == 'run_python' else call['name']}", ""]
        L += [f"> {x}" if x.strip() else ">" for x in clean(m.get("reasoning_content") or "").strip().splitlines()] + [""]
        if m.get("content"):
            L += [clean(m["content"].strip()), ""]
        for k, v in call["arguments"].items():
            v = clean(v if isinstance(v, str) else json.dumps(v)).strip()
            L += ["~~~python", v, "~~~", ""] if k == "code" else [f"**{k}:** {v}", ""]
    return "\n".join(L)


def save(folder, max_tokens):
    rows = collect(folder, max_tokens)
    with open(os.path.join(os.path.dirname(folder), "examples.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for _, why, _, e in rows:
            if not why:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    out = os.path.join(AGENTS, "results", "lora")
    os.makedirs(out, exist_ok=True)
    text = report(rows, len(claims()), max_tokens)
    with open(os.path.join(out, "examples.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    good = sorted((r for r in rows if not r[1]), key=lambda r: (r[0]["kind"] != "2 parts", (r[2].get("summary") or {}).get("max_context_used") or 0))
    if good:                                                         # a short one with two parts, for the curious
        with open(os.path.join(out, "one_example.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(readable(good[0][3], good[0][0]))
    with open(os.path.join(out, "solved.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["claim", "task", "kind", "true", "said", "used", "why_not", "tokens", "context", "seconds"])
        for c, why, r, _ in rows:
            s = r.get("summary") or {}
            w.writerow([c["id"], c["task"], c["kind"], c["best"], (r.get("result") or {}).get("verdict"), int(not why), why, s.get("coder_tokens"), s.get("max_context_used"), s.get("seconds_total")])
    return rows, text


def block(folder, hours, jobs, max_tokens, extra):
    """Solves claims until the time is over. Ctrl+C: the runs in work are lost, nothing else."""
    todo = [c for c in claims() if not run_of(c, folder)]
    end, start, done, good = time.time() + 3600 * hours, time.time(), 0, 0
    print(f"{len(todo)} claims are waiting. This block ends at {dt.datetime.fromtimestamp(end):%H:%M}.", flush=True)

    def one(c):
        args = ["--no-review", "--script-threads", "4", "--timeout", TIMEOUT.get(c["task"], "60"), *extra]
        return c, run_item(c, 1, folder, args, 900, c["task"])
    with ThreadPoolExecutor(jobs) as pool:
        work = set()
        try:
            while todo or work:
                while todo and len(work) < jobs and time.time() < end:
                    work.add(pool.submit(one, todo.pop(0)))
                if not work:
                    break
                ready, work = wait(work, return_when=FIRST_COMPLETED)
                for f in ready:
                    c, row = f.result()
                    done, found = done + 1, run_of(c, folder)
                    why = "no verdict"
                    if found:
                        with open(os.path.join(found[0], "messages.json"), encoding="utf-8") as h:
                            why = judge(c, found[1], json.load(h), max_tokens)
                    good += not why
                    print(f"[{done}] {c['id']} ({c['kind']}): {row['verdict_final']}, true is {c['best']}. {why or 'good example'}. "
                          f"{good} examples in this block, {done / (time.time() - start) * 3600:.0f} claims per hour", flush=True)
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            print("Stopped.")
    left = sum(not run_of(c, folder) for c in claims())
    print(f"{done} claims were solved in this block, {left} are left"
          + (f": about {left / done * (time.time() - start) / 3600:.1f} hours more. The training can also start with fewer." if done and left else "."), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hours", type=float, default=2)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=14000)
    ap.add_argument("--out", default=os.path.join(RUNS, "examples"))
    ap.add_argument("--show", action="store_true", help="do not solve anything, only count")
    a, extra = ap.parse_known_args()                             # the rest goes to step5_agent.py
    os.makedirs(a.out, exist_ok=True)
    if not a.show:
        block(a.out, a.hours, a.jobs, a.max_tokens, extra)
    print("\n" + save(a.out, a.max_tokens)[1])


if __name__ == "__main__":
    main()
