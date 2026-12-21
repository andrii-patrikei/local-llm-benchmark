"""Step 7, first test: can the LEAD researcher foresee results, with or without RAG?

For every hypothesis in an eval set (answers already known from real runs), the lead
(Nemotron 3.5 Bolt 74B on the laptop, port 8084) gets the experiment context and,
with --index, the top library passages for that hypothesis. It must PREDICT the
verdict before any code runs, say how sure it is and which passages helped.

Why this is useful: a lead that predicts well can skip hopeless or already-known
hypotheses and send only the interesting ones to the coder.
The same script, run without --index, gives the "big model alone" baseline.

Usage (laptop: lead on 8084, EmbeddingGemma on 8083):
  python step7_lead_rag.py --index ../../indexes/som_stats           # big model + RAG
  python step7_lead_rag.py                                            # big model alone
  python step7_lead_rag.py --index ../../indexes/som_stats --thinking on
  python step7_lead_rag.py --only init_uniform,grid1010_used --repeats 3
  python step7_lead_rag.py --role researcher                          # any config role
  python step7_lead_rag.py --index ../../indexes/som_stats --search hybrid   # BM25 + meaning
  python step7_lead_rag.py --index ../../indexes/som_stats --search hybrid --topic "self-organizing map SOM"

Results: runs/lead_rag/<tag>_<time>/  results.csv, results.jsonl (full prompts and
answers), summary.md. Copy the ones worth keeping to results/lead_rag/.
"""
import argparse
import copy
import csv
import datetime as dt
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from llm import Model, load_config  # noqa: E402

VERDICTS = ["SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE"]

LEAD_SYSTEM = """\
You are the lead researcher of a small team. Before anyone writes code, you
predict how a test of the hypothesis will turn out, so the team only spends
time on hypotheses worth testing.

The experiment:
{context}

Answer with ONLY a JSON object, no other text, at most about 120 words in total:
{{"verdict": one of "SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE",
  "confidence": a number from 0 to 1,
  "why": "one or two sentences: the mechanism you expect",
  "passages_used": [numbers of library passages that helped, or []],
  "worth_testing": true or false,
  "follow_up": "one better or sharper hypothesis, or empty"}}
"""

NOTEBOOK_HEADER = """\
Lab notebook: results of EARLIER experiments on this same setup (same code, data
and defaults). The hypothesis you judge was not among them. Use them where they
tell you how this particular map behaves; name the entries you used as "N3" etc.
in passages_used.
"""

RAG_HEADER = """\
Library passages (Stack Exchange, docs, Wikipedia) found by library search
for this hypothesis. They may be partly or fully irrelevant; use only what helps
and name the passages you used.
"""


def extract_json(text):
    """First JSON object in a reply (models sometimes add ``` fences or a sentence)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    raw = text[start:i + 1]
                    latex = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', raw)
                    # 3rd try: a stray quote between two fields:  "...",\n" "why": -> "...", "why":
                    stray = re.sub(r'",\s*"\s*"(\w+)"\s*:', r'", "\1":', latex)
                    for cand in (raw, latex, stray):
                        try:                       # 2nd try: LaTeX like $\alpha$ -> $\\alpha$
                            return json.loads(cand)
                        except json.JSONDecodeError:
                            pass
                    break
        start = text.find("{", start + 1)
    return None


def normalize_verdict(v):
    """'Partly supported' -> PARTLY_SUPPORTED; anything unknown -> ''."""
    v = re.sub(r"[\s\-]+", "_", str(v or "").strip().upper())
    if v in VERDICTS:
        return v
    for name in VERDICTS:                # e.g. "REJECTED." or "LIKELY_REJECTED"
        if name in v:
            return name
    return ""


def score(pred, item):
    v = normalize_verdict((pred or {}).get("verdict"))
    return {"verdict": v, "correct": v in item["accept"], "best": v == item["best"]}


def lead_model(cfg, role, thinking):
    if role not in cfg:
        raise SystemExit(f'config.json has no "{role}" section (see config.laptop.example.json)')
    r = cfg[role]
    extra = copy.deepcopy(r.get("extra_body") or {})
    if thinking != "config":
        extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = (thinking == "on")
    return Model(role, r["url"], cfg["_key"], r.get("model", role),
                 sampling=r.get("sampling"), extra_body=extra, timeout=1800)


def build_prompt(item, rag, k, mode="vector", topic="", notebook=None, nb_k=0):
    """User message for one hypothesis, plus what was retrieved (for the log).

    The topic words go into the meaning (vector) query only. In hybrid mode the
    keyword query is the hypothesis alone, so its specific words ("PCA",
    "topographic error") decide the keyword ranking instead of the topic words,
    which match every SOM thread equally. Keyword-only mode keeps the topic.
    """
    user = f"Hypothesis to judge:\n{item['hypothesis']}\n"
    log = {"hits": [], "notebook": [], "notebook_dropped": []}
    if rag:
        from rag.index import format_hits
        index, embedder = rag
        with_topic = (topic + ": " if topic else "") + item["hypothesis"]
        qvec = embedder.embed_query(with_topic) if mode != "keyword" else None
        qtext = with_topic if mode == "keyword" else item["hypothesis"]
        hits = index.search(qvec, k=k, query_text=qtext, mode=mode)
        user = RAG_HEADER + "\n" + format_hits(hits) + "\n\n" + user
        log["hits"] = [{"title": h["title"], "zim": h["zim"], "score": h["score"]} for h in hits]
    if notebook is not None:
        kept, dropped = notebook.select(item, k=nb_k)
        if kept:
            user = NOTEBOOK_HEADER + "\n" + notebook.format(kept) + "\n\n" + user
        log["notebook"] = [e["hypothesis"] for e in kept]
        log["notebook_dropped"] = [f"{why}: {e['hypothesis']}" for e, why in dropped]
    return user, log


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return -1.0


def summarize(rows, info):
    n = len(rows)
    ok = [r for r in rows if not r["error"]]

    def mean(key):
        vals = [float(r[key]) for r in ok if r[key] not in ("", None)]
        return sum(vals) / len(vals) if vals else 0.0

    correct = sum(r["correct"] for r in ok)
    best = sum(r["best"] for r in ok)
    # Calibration: is it more often right when it says it is sure?
    sure = [r for r in ok if _num(r["confidence"]) >= 0.7]
    # Dumb baseline: always answer the single verdict that is accepted most often.
    base_v, base_n = max(((v, sum(v in r["accept"].split("|") for r in rows)) for v in VERDICTS),
                         key=lambda t: t[1])
    sure_ok = sum(r["correct"] for r in sure)
    mode = "RAG %s (k=%d)" % (info["index"], info["k"]) if info["index"] else "no RAG"
    lines = [
        f"# Lead prediction test: {info['tag']}",
        "",
        f"- Model: {info['server'].get('model_path')}",
        f"- Mode: {mode}, thinking {info['thinking']}",
        f"- Lab notebook: {info.get('notebook') or 'no'}",
        f"- Set: {info['set']} ({n} runs, {len(rows) - len(ok)} errors)",
        f"- Date: {info['date']}",
        "",
        "| | |",
        "|---|---|",
        f"| Correct verdict (any accepted) | {correct}/{len(ok)} |",
        f"| Exact best verdict | {best}/{len(ok)} |",
        f"| Baseline: always {base_v} | {base_n}/{n} |",
        f"| Correct when confidence >= 0.7 | {sure_ok}/{len(sure)} |",
        f"| Mean output tokens | {mean('completion_tokens'):.0f} |",
        f"| Mean prompt tokens | {mean('prompt_tokens'):.0f} |",
        f"| Mean seconds per item | {mean('seconds'):.1f} |",
        f"| Mean tokens/s | {mean('tokens_per_s'):.1f} |",
        "",
        "| Item | Expected | Predicted | Conf. | OK | Passages used |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = "ERR" if r["error"] else ("yes" if r["correct"] else "no")
        lines.append(f"| {r['item']} | {r['expected_best']} | {r['verdict'] or '-'} | "
                     f"{r['confidence']} | {mark} | {r['passages_used']} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default=os.path.join(HERE, "evals", "hypotheses_v1.json"))
    ap.add_argument("--index", help="RAG index folder; leave out for the no-RAG baseline")
    ap.add_argument("-k", type=int, default=4, help="library passages per hypothesis")
    ap.add_argument("--notebook", action="store_true",
                    help="add the lab notebook (earlier results on this task, leave-one-out)")
    ap.add_argument("--notebook-k", type=int, default=0,
                    help="notebook entries per item; 0 = all that are left after leave-one-out")
    ap.add_argument("--topic", default="",
                    help='words added in front of the search query, e.g. "self-organizing map SOM"')
    ap.add_argument("--search", choices=["vector", "keyword", "hybrid"], default="vector",
                    help="how library passages are found (with --index)")
    ap.add_argument("--role", default="lead", help='config.json section to use (default "lead")')
    ap.add_argument("--thinking", choices=["on", "off", "config"], default="off")
    ap.add_argument("--only", help="comma-separated item ids")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "lead_rag"),
                    help="parent folder for the run folder")
    args = ap.parse_args()

    with open(args.set, encoding="utf-8") as f:
        evalset = json.load(f)
    items = evalset["items"]
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i["id"] in wanted]
        if not items:
            raise SystemExit(f"no items match --only {args.only}")

    from tasks import load_task
    task = load_task(evalset.get("task", "som_iris"))
    cfg = load_config()
    lead = lead_model(cfg, args.role, args.thinking)
    # task.context, not full_context: findings.md holds answers to some items
    system = LEAD_SYSTEM.format(context=task.context.strip())

    rag = None
    if args.index:
        from rag.index import Index, embedder_from_config
        rag = (Index(args.index), embedder_from_config(cfg) if args.search != "keyword" else None)

    notebook = None
    if args.notebook:
        from rag.notebook import Notebook
        notebook = Notebook.load(evalset.get("task", "som_iris"), [args.set])

    mode = (f"rag{args.k}" + ("" if args.search == "vector" else args.search)) if rag else "norag"
    if notebook is not None:
        mode += "_nb" + (str(args.notebook_k) if args.notebook_k else "all")
    tag = args.tag or f"{args.role}_{mode}_think{args.thinking}"
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out, f"{tag}_{stamp}")
    os.makedirs(out, exist_ok=True)

    info = {"tag": tag, "set": evalset.get("name", os.path.basename(args.set)),
            "index": (args.index + ("" if args.search == "vector" else f" [{args.search}]"))
                     if args.index else "", "k": args.k, "thinking": args.thinking,
            "notebook": (f"{len(notebook.entries)} entries, "
                         f"{'all' if not args.notebook_k else args.notebook_k} per item, leave-one-out")
                        if notebook is not None else "",
            "date": stamp, "server": lead.server_info()}
    if "error" in info["server"]:
        try:
            os.rmdir(out)                          # leave no empty run folder behind
        except OSError:
            pass
        r = cfg[args.role]
        raise SystemExit(f'Cannot reach the "{args.role}" server at {r["url"]}:\n'
                         f'  {info["server"]["error"]}\n'
                         "Is the machine awake and the llama-server window running? "
                         "Try: python check_servers.py")
    print(f"Lead: {info['server'].get('model_path')}  mode: {mode}  thinking: {args.thinking}")

    fields = ["item", "repeat", "expected_best", "accept", "verdict", "correct", "best",
              "confidence", "worth_testing", "passages_used", "prompt_tokens",
              "completion_tokens", "seconds", "tokens_per_s", "finish_reason", "error"]
    rows = []
    with open(os.path.join(out, "results.jsonl"), "w", encoding="utf-8") as log:
        for item in items:
            for rep in range(1, args.repeats + 1):
                row = dict.fromkeys(fields, "")
                row.update(item=item["id"], repeat=rep, expected_best=item["best"],
                           accept="|".join(item["accept"]), correct=False, best=False)
                user, hits = build_prompt(item, rag, args.k, args.search, args.topic,
                                          notebook, args.notebook_k)
                try:
                    r = lead.chat(system, user, max_tokens=args.max_tokens)
                    pred = extract_json(r["answer"])
                    s = score(pred, item)
                    row.update(verdict=s["verdict"], correct=s["correct"], best=s["best"],
                               prompt_tokens=r["prompt_tokens"],
                               completion_tokens=r["completion_tokens"],
                               seconds=r["seconds"], tokens_per_s=r["tokens_per_s"],
                               finish_reason=r["finish_reason"])
                    if pred:
                        row.update(confidence=pred.get("confidence", ""),
                                   worth_testing=pred.get("worth_testing", ""),
                                   passages_used=pred.get("passages_used", ""))
                    else:
                        row["error"] = "no JSON in answer"
                except Exception as e:                 # server down, timeout, ...
                    r, pred = {}, None
                    row["error"] = str(e)[:200]
                rows.append(row)
                log.write(json.dumps({"item": item["id"], "repeat": rep, "system": system,
                                      "user": user, **hits, "reply": r,
                                      "parsed": pred, "row": row}, ensure_ascii=False) + "\n")
                log.flush()
                mark = "ERR" if row["error"] else ("ok " if row["correct"] else "no ")
                print(f"  {mark} {item['id']:<28} expected {item['best']:<17} "
                      f"got {row['verdict'] or '-':<17} {row['seconds'] or '-'} s")

    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summarize(rows, info))
    ok = sum(r["correct"] for r in rows)
    print(f"\n{ok}/{len(rows)} correct. Results in {out}")


if __name__ == "__main__":
    main()
