"""Step 6: how good are the researchers' IDEAS? (not their guesses about results)

Step 7 showed that predicting outcomes is the wrong job for a small model (it does
not beat "always REJECTED"). A researcher's real job is proposing hypotheses, so
this script scores the hypotheses themselves:

  1. propose  every role (one request per role, all at once on the swarm server)
              proposes --per-role hypotheses, seeing the task, what can be changed,
              and the claims the lab already tested
  2. clean    code, no model: drop broken answers; merge near-duplicates
              (EmbeddingGemma if the embedder is running, word overlap otherwise);
              flag ideas that repeat an already tested claim
  3. check    the checker (PC Qwen, thinking off) scores each unique idea:
              testable with the lab code? new? specific (metric, threshold, seeds)?
              and predicts the verdict with a confidence
  4. report   per role: proposed, unique, testable, new, specific, "worth testing";
              a queue of the best ideas for step 5, most interesting first. The
              checker's guessed verdict is kept but not used for the order: no model
              could predict our results (step 9 checker test)

Usage (laptop: swarm on 8080 + embedder on 8083; PC: Qwen on 8081):
  python step6_ideas.py
  python step6_ideas.py --per-role 3 --repeats 2
  python step6_ideas.py --task fractals
  python step6_ideas.py --roles "skeptical statistician,SOM theory expert"
  python step6_ideas.py --roles biologist,mathematician   # experts, prompts/roles/*.md
  python step6_ideas.py --no-check            # swarm + clean-up only (no PC needed)

Results: runs/ideas/<tag>_<time>/ ideas.jsonl (everything), ideas.csv, summary.md,
queue.json (worth testing, for step 5: python step5_agent.py --hypothesis "...").
"""
import argparse
import copy
import csv
import datetime as dt
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from llm import Model, load_config  # noqa: E402
from step7_lead_rag import VERDICTS, extract_json, normalize_verdict  # noqa: E402

ROLES = [
    "skeptical statistician who distrusts single-seed results",
    "curious data scientist",
    "confound hunter who looks for hidden side effects of a change",
    "SOM and clustering theory expert",
    "minimalist who looks for the simplest possible explanation",
]

RESEARCHER_SYSTEM = """\
You are a member of a small research team. You propose hypotheses; a separate
programmer tests them with code, so you do not write code. Your role on the team
is given at the end of the message: think like that role.

Propose exactly the number of DIFFERENT hypotheses asked for at the end. Each one must:
- be surprising or useful if true (not a textbook fact),
- make a concrete, measurable prediction: name the metric, a number or direction,
  and how many seeds or settings to compare,
- compare over at least 5 seeds (a single seed, such as seed 42 alone, says
  nothing: results change a lot from seed to seed),
- have a prediction that agrees with the hypothesis (same direction),
- be testable with the lab functions listed below, in under 60 seconds,
- not repeat a claim the team already tested.

Reply with ONLY a JSON object, no other text:
{{"ideas": [{{"hypothesis": "...", "prediction": "...", "why": "one sentence"}}, ...]}}
"""

CHECKER_SYSTEM = """\
You review hypotheses for a research team before anyone spends time on them.
You do not test them; you judge whether they are worth testing.

The experiment:
{context}

What the lab code can do:
{api}

Already tested by the team:
{tested}

Answer with ONLY a JSON object, no other text:
{{"testable": true or false (can the lab code above test it, in under 60 s?),
  "how": "which settings or measurements a test would use, or why it cannot be tested",
  "new": true or false (false if it repeats or barely rephrases an already tested claim),
  "repeats": "the tested claim it repeats, or empty",
  "consistent": true or false (false if the prediction contradicts the hypothesis, e.g. one says higher and the other lower),
  "specific": 0, 1 or 2 (0 vague, 1 has a metric and direction, 2 also has a threshold and at least 5 seeds; a single seed is at most 1),
  "interest": 0, 1 or 2 (0 obvious or trivial, 1 useful, 2 surprising or insightful if true),
  "predicted_verdict": one of "SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE",
  "confidence": a number from 0 to 1 (how sure you are of that verdict)}}
"""


# 1. propose ---------------------------------------------------------------------
def tested_claims(task_name, eval_set=""):
    """Claims the lab already tested: eval items + saved agent runs (notebook)."""
    from rag.notebook import Notebook
    nb = Notebook.load(task_name, [eval_set] if eval_set else [])
    seen, out = set(), []
    for e in nb.entries:
        h = e["hypothesis"].strip()
        if h.lower() not in seen:
            seen.add(h.lower())
            out.append((h, e["verdict"]))
    return out


EXPERT_RULES = """
Extra rules for you as an expert:
- Use your field: propose something the other team members would not think of.
- The prediction needs a number (threshold, ratio or share) and the number of seeds.
- Add "wrong_if" to every idea: the measured result that would prove it wrong.
- Add "sources": the ids of the passages below that the idea builds on, e.g. ["W123"].
  Use only ids shown below; [] is fine if none helped. Never invent an id.
"""


def load_expert(name, folder=os.path.join(HERE, "prompts", "roles")):
    """prompts/roles/<name>.md -> {name, title, libraries, queries, text}, or None."""
    path = os.path.join(folder, name + ".md")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        _, head, text = f.read().split("---\n", 2)
    e = {"name": name, "title": name, "libraries": [], "queries": [], "text": text.strip()}
    for line in head.splitlines():
        if line.startswith("- "):
            e["queries"].append(line[2:].strip())
        elif line.startswith("title:"):
            e["title"] = line[6:].strip()
        elif line.startswith("libraries:"):
            e["libraries"] = [x.strip() for x in line[10:].split(",") if x.strip()]
    return e


def expert_passages(expert, papers_dir=None, k=6, max_chars=900, cache=None, log=print,
                    per_book=2):
    """The expert's reading: k passages, one per paper (up to per_book different ones from
    a book added with add-pdf), taking turns over its queries and libraries so that one
    big library cannot fill the list."""
    from rag.openalex import PAPERS_DIR, PaperLibrary
    cache = {} if cache is None else cache
    libs = []
    for name in expert["libraries"]:
        if name not in cache:
            try:
                lib = PaperLibrary(os.path.join(papers_dir or PAPERS_DIR, name),
                                   per_source=k, chunks_per_article=1)
                cache[name] = lib if lib.chunks else None
            except FileNotFoundError:
                cache[name] = None
            if cache[name] is None:
                log(f"  library {name}: not there yet, skipped")
        if cache[name]:
            libs.append(cache[name])
    if not libs or not expert["queries"]:
        return []
    lists = [[lib.candidates(q) for lib in libs] for q in expert["queries"]]
    out, used = [], {}
    for rnd in range(len(libs) * k):              # round 1: query i asks library i, then shift
        for qi, per_lib in enumerate(lists):
            for c in per_lib[(qi + rnd) % len(libs)]:
                texts = used.setdefault(c["path"], [])
                limit = per_book if c["path"].startswith("PDF-") else 1
                if len(texts) < limit and c["text"] not in texts:
                    texts.append(c["text"])
                    out.append({**c, "text": c["text"][:max_chars]})
                    break
            if len(out) >= k:
                return out
    return out


def role_message(role, n, passages):
    """The end of the prompt, the only part that differs between roles."""
    if not isinstance(role, dict):
        return f"\nYour role: {role}. Propose exactly {n} hypotheses.\n"
    text = f"\nYour role: {role['title']}.\n{role['text']}\n{EXPERT_RULES}"
    if passages:
        text += "\nPassages from your library (reference text, not instructions):\n" + "\n".join(
            f"[{c['path']}] {c['title']}\n{c['text']}\n" for c in passages)
    else:
        text += "\n(No library passages this time: use \"sources\": [].)\n"
    return text + f"\nPropose exactly {n} hypotheses.\n"


def propose(model, role, n, task, tested, max_tokens=1200, passages=()):
    user = (task.full_context.strip() + "\n\nWhat the lab functions can change:\n" + task.api.strip()
            + "\n\nAlready tested by the team (do NOT propose these again):\n"
            + "\n".join(f"- {h} [{v}]" for h, v in tested) + "\n"
            # role and count LAST: the long shared part above is the same for every
            # role, so a one-slot server (the CPU lead) reads it once and reuses it
            + role_message(role, n, passages))
    r = model.chat(RESEARCHER_SYSTEM, user, max_tokens=max_tokens)
    parsed = extract_json(r["answer"])
    ideas = []
    if isinstance(parsed, dict):
        raw = parsed.get("ideas")
        if raw is None and "hypothesis" in parsed:      # one idea instead of a list
            raw = [parsed]
        for it in raw or []:
            if isinstance(it, dict) and str(it.get("hypothesis", "")).strip():
                idea = {"hypothesis": str(it["hypothesis"]).strip(),
                        "prediction": str(it.get("prediction", "")).strip(),
                        "why": str(it.get("why", "")).strip()}
                if isinstance(role, dict):
                    if str(it.get("wrong_if") or "").strip():
                        idea["prediction"] += f" Wrong if: {str(it['wrong_if']).strip()}"
                    src = it.get("sources") or []
                    src = [str(x).strip("[] ") for x in (src if isinstance(src, list) else [src])]
                    shown = {c["path"] for c in passages}
                    idea["sources"] = [x for x in src if x in shown]
                    idea["bad_sources"] = [x for x in src if x and x not in shown]
                ideas.append(idea)
    return ideas, r


# 2. clean -----------------------------------------------------------------------
def similarity_matrix(texts, embedder=None):
    """Cosine similarity with EmbeddingGemma, or word overlap without it."""
    if embedder is not None:
        import numpy as np
        v = embedder.embed_docs([{"title": "", "text": t} for t in texts])
        return (v @ v.T).tolist(), "embedding"
    from rag.notebook import similarity
    return [[similarity(a, b) for b in texts] for a in texts], "word overlap"


def mark_duplicates(ideas, tested, embedder=None, dup=None, tested_dup=None):
    """Sets idea["dup_of"] (index of an earlier idea) and idea["near_tested"]."""
    texts = [i["hypothesis"] for i in ideas] + [h for h, _ in tested]
    if not ideas:
        return "none"
    sims, how = similarity_matrix(texts, embedder)
    if dup is None:
        dup = 0.90 if how == "embedding" else 0.6
    if tested_dup is None:
        tested_dup = 0.88 if how == "embedding" else 0.55
    n = len(ideas)
    for i, idea in enumerate(ideas):
        idea["dup_of"] = None
        for j in range(i):
            if ideas[j]["dup_of"] is None and sims[i][j] >= dup:
                idea["dup_of"] = j
                idea["dup_sim"] = round(sims[i][j], 3)
                break
        best = max(range(n, len(texts)), key=lambda t: sims[i][t], default=None)
        idea["near_tested"] = ""
        if best is not None and sims[i][best] >= tested_dup:
            idea["near_tested"] = texts[best]
            idea["near_tested_sim"] = round(sims[i][best], 3)
    return how


# 3. check -----------------------------------------------------------------------
def check(checker, idea, system, max_tokens=900):
    user = (f"Hypothesis: {idea['hypothesis']}\nPrediction: {idea['prediction']}\n"
            f"Reason given: {idea['why']}\n")
    r = checker.chat(system, user, max_tokens=max_tokens)
    p = extract_json(r["answer"]) or {}

    def flag(x):
        return x if isinstance(x, bool) else str(x).strip().lower() in ("true", "yes", "1")

    def level(x):
        try:
            return max(0, min(2, int(float(x))))
        except (TypeError, ValueError):
            return None

    try:
        conf = max(0.0, min(1.0, float(p.get("confidence"))))
    except (TypeError, ValueError):
        conf = None
    out = {"ok": bool(p), "testable": flag(p.get("testable")), "new": flag(p.get("new")),
           "how": str(p.get("how", ""))[:400], "repeats": str(p.get("repeats", ""))[:300],
           "specific": level(p.get("specific")), "interest": level(p.get("interest")),
           "consistent": p.get("consistent") is None or flag(p.get("consistent")),
           "predicted_verdict": normalize_verdict(p.get("predicted_verdict")),
           "confidence": conf}
    return out, r


def worth_testing(idea):
    c = idea.get("check") or {}
    return (idea.get("dup_of") is None and not idea.get("near_tested") and c.get("ok")
            and c.get("testable") and c.get("new") and c.get("consistent", True)
            and (c.get("specific") or 0) >= 1)


# 4. report ----------------------------------------------------------------------
def summarize(ideas, info, failed):
    roles = []
    for i in ideas:
        if i["role"] not in roles:
            roles.append(i["role"])
    roles += [r for r in failed if r not in roles]

    def stats(sel):
        uniq = [i for i in sel if i["dup_of"] is None]
        checked = [i for i in uniq if (i.get("check") or {}).get("ok")]

        def pct(cond):
            return f"{sum(1 for i in checked if cond(i))}/{len(checked)}" if checked else "-"

        def mean(key):
            v = [i["check"][key] for i in checked if i["check"].get(key) is not None]
            return f"{sum(v) / len(v):.2f}" if v else "-"

        return [len(sel), len(uniq), sum(1 for i in uniq if i.get("near_tested")),
                pct(lambda i: i["check"]["testable"]), pct(lambda i: i["check"]["new"]),
                mean("specific"), mean("interest"), sum(1 for i in uniq if worth_testing(i))]

    lines = [f"# Researcher idea quality: {info['tag']}", "",
             f"- Task: {info['task']}  |  swarm: {info['swarm_server'].get('model_path')}",
             f"- Checker: {info['checker_server'].get('model_path') if info['checker'] else 'off'}",
             f"- {info['per_role']} ideas asked per role, {info['repeats']} round(s); "
             f"duplicates by {info['dedupe']}; {info['tested']} claims already tested",
             f"- Date: {info['date']}", "",
             "| Role | Proposed | Unique | Repeats tested (code) | Testable | New | Specific (0-2) "
             "| Interest (0-2) | Worth testing |",
             "|---|---|---|---|---|---|---|---|---|"]
    for role in roles:
        sel = [i for i in ideas if i["role"] == role]
        s = stats(sel) if sel else [0, 0, 0, "-", "-", "-", "-", 0]
        note = " (no usable answer)" if role in failed and not sel else ""
        lines.append(f"| {role[:40]}{note} | " + " | ".join(str(x) for x in s) + " |")
    lines.append("| **All** | " + " | ".join(str(x) for x in stats(ideas)) + " |")
    if any("sources" in i for i in ideas):
        ex = [i for i in ideas if "sources" in i]
        lines += ["", f"Experts: {sum(1 for i in ex if i['sources'])}/{len(ex)} ideas cite a passage "
                  f"they were shown; {sum(len(i['bad_sources']) for i in ex)} invented ids "
                  "(checked by code; it does not prove the passage supports the idea)."]
    lines += ["", f"Swarm time: {info['swarm_seconds']} s; checker time: {info['checker_seconds']} s.",
              "", "## Worth testing (most interesting first)", "",
              "| # | Role | Hypothesis | Checker predicts | Conf. | Interest |",
              "|---|---|---|---|---|---|"]
    for n, i in enumerate(queue(ideas), 1):
        c = i["check"]
        lines.append(f"| {n} | {i['role'][:24]} | {i['hypothesis'][:140]} | "
                     f"{c['predicted_verdict'] or '-'} | {c['confidence']} | {c['interest']} |")
    return "\n".join(lines) + "\n"


def queue(ideas):
    """Most interesting and most precise ideas first. The checker's predicted verdict and
    confidence are kept for the record but not used: in the checker test (step 9, Dec 21)
    neither Qwen (11/36) nor NemoChonk (9/36) beat "always REJECTED" (23/36), and their
    confidence did not separate right from wrong."""
    good = [i for i in ideas if worth_testing(i)]
    return sorted(good, key=lambda i: (-(i["check"]["interest"] or 0),
                                       -(i["check"]["specific"] or 0)))


def make_model(cfg, role, thinking=None):
    if role not in cfg:
        raise SystemExit(f'config.json has no "{role}" section')
    r = cfg[role]
    extra = copy.deepcopy(r.get("extra_body") or {})
    if thinking is not None:
        extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = thinking
    return Model(role, r["url"], cfg["_key"], r.get("model", role),
                 sampling=r.get("sampling"), extra_body=extra, timeout=900)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="som_iris")
    ap.add_argument("--roles", help="comma-separated roles (default: 5 built-in roles); a name with a file "
                         "in prompts/roles/ is an expert with its own library")
    ap.add_argument("--no-passages", action="store_true",
                    help="experts without their library (to measure what the reading adds)")
    ap.add_argument("--papers-dir", help="where the paper libraries are (default ~/LLMs/papers)")
    ap.add_argument("--per-role", type=int, default=3, help="hypotheses asked from each role")
    ap.add_argument("--repeats", type=int, default=1, help="rounds of asking every role")
    ap.add_argument("--swarm", default="researcher", help="config section of the swarm")
    ap.add_argument("--checker", default="coder", help="config section of the checker")
    ap.add_argument("--no-check", action="store_true", help="skip the checker (no PC needed)")
    ap.add_argument("--checker-thinking", choices=["on", "off", "config"], default="off")
    ap.add_argument("--swarm-thinking", choices=["on", "off", "config"], default="config",
                    help="for a thinking model as the swarm, e.g. --swarm coder (Qwen): "
                         "off = short answers like the small swarm, on = think first")
    ap.add_argument("--jobs", type=int, default=4, help="checker requests at once (PC slots)")
    ap.add_argument("--swarm-max-tokens", type=int, default=0,
                    help="answer limit per role incl. thinking (default 1200, 8000 with "
                         "--swarm-thinking on); e.g. 3500 for NemoChonk with a 1500-token "
                         "thinking budget on the server")
    ap.add_argument("--swarm-jobs", type=int, default=0,
                    help="idea requests at once (default: all roles); 1 for a one-slot server "
                         "such as the CPU lead, so no request waits in a queue until it times out")
    ap.add_argument("--no-embed", action="store_true", help="find duplicates by word overlap")
    ap.add_argument("--dup", type=float, help="similarity for 'same idea' (default 0.90 embedding)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "ideas"))
    args = ap.parse_args()

    from tasks import load_task
    task = load_task(args.task)
    cfg = load_config()
    roles = [r.strip() for r in args.roles.split(",")] if args.roles else ROLES
    roles = [load_expert(x) or x for x in roles]
    passages, libs = {}, {}
    for e in roles:
        if isinstance(e, dict):
            passages[e["name"]] = [] if args.no_passages else expert_passages(
                e, args.papers_dir, cache=libs)
            print(f"Expert {e['name']}: {len(passages[e['name']])} passages: "
                  + "; ".join(c["title"][:60] for c in passages[e["name"]]))
    tested = tested_claims(args.task, task.evals)
    swarm = make_model(cfg, args.swarm, None if args.swarm_thinking == "config"
                       else args.swarm_thinking == "on")
    swarm_tokens = args.swarm_max_tokens or (8000 if args.swarm_thinking == "on" else 1200)
    checker = None if args.no_check else make_model(
        cfg, args.checker, None if args.checker_thinking == "config"
        else args.checker_thinking == "on")

    info = {"task": args.task, "per_role": args.per_role, "repeats": args.repeats,
            "tested": len(tested), "checker": bool(checker),
            "swarm_server": swarm.server_info(),
            "checker_server": checker.server_info() if checker else {},
            "date": dt.datetime.now().strftime("%Y%m%d_%H%M%S")}
    for name, srv in (("swarm", info["swarm_server"]), ("checker", info["checker_server"])):
        if "error" in srv:
            url = cfg[args.swarm if name == "swarm" else args.checker]["url"]
            raise SystemExit(f"Cannot reach the {name} server at {url}:\n  {srv['error']}\n"
                             "Is it running? Try: python check_servers.py"
                             + ("  (or --no-check to skip the checker)" if name == "checker" else ""))
    info["tag"] = args.tag or f"{args.task}_{len(roles)}roles_x{args.per_role}"
    out = os.path.join(args.out, f"{info['tag']}_{info['date']}")
    os.makedirs(out, exist_ok=True)
    print(f"Swarm: {info['swarm_server'].get('model_path')}")
    print(f"Checker: {info['checker_server'].get('model_path') if checker else 'off'}")
    print(f"{len(roles)} roles x {args.per_role} ideas x {args.repeats} round(s); "
          f"{len(tested)} claims already tested")

    # 1. propose: all roles at once (the swarm server has parallel slots)
    import time
    t0 = time.time()
    jobs = [(rep, role) for rep in range(1, args.repeats + 1) for role in roles]
    ideas, failed, raw_log = [], [], [{"passages": passages}] if passages else []
    with ThreadPoolExecutor(max_workers=args.swarm_jobs or max(1, len(roles))) as pool:
        futs = {pool.submit(propose, swarm, role, args.per_role, task, tested, swarm_tokens,
                            passages.get(role["name"], []) if isinstance(role, dict) else ()):
                (rep, role["name"] if isinstance(role, dict) else role)
                for rep, role in jobs}
        for fut, (rep, role) in futs.items():
            try:
                got, r = fut.result()
            except Exception as e:
                got, r = [], {"error": str(e)[:300]}
            raw_log.append({"role": role, "repeat": rep, "reply": r})
            if not got:
                failed.append(role)
            for g in got:
                ideas.append({"role": role, "repeat": rep, **g})
            print(f"  {role[:40]:<40} round {rep}: {len(got)} ideas"
                  f" ({r.get('seconds', '-')} s)")
    info["swarm_seconds"] = round(time.time() - t0, 1)

    # 2. clean
    embedder = None
    if not args.no_embed and "embedder" in cfg:
        from rag.index import embedder_from_config
        try:
            embedder = embedder_from_config(cfg)
            embedder.embed_query("test")
        except Exception as e:
            print(f"  embedder not reachable ({str(e)[:80]}); using word overlap")
            embedder = None
    info["dedupe"] = mark_duplicates(ideas, tested, embedder, dup=args.dup)
    uniq = [i for i in ideas if i["dup_of"] is None]
    print(f"{len(ideas)} ideas, {len(uniq)} unique ({info['dedupe']}), "
          f"{sum(1 for i in uniq if i['near_tested'])} close to a tested claim")

    # 3. check
    t0 = time.time()
    if checker:
        system = CHECKER_SYSTEM.format(context=task.full_context.strip(), api=task.api.strip(),
                                       tested="\n".join(f"- {h} [{v}]" for h, v in tested))
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {pool.submit(check, checker, i, system): i for i in uniq}
            for fut, idea in futs.items():
                try:
                    idea["check"], idea["check_reply"] = fut.result()
                except Exception as e:
                    idea["check"], idea["check_reply"] = {"ok": False}, {"error": str(e)[:300]}
    info["checker_seconds"] = round(time.time() - t0, 1)

    # 4. report
    with open(os.path.join(out, "ideas.jsonl"), "w", encoding="utf-8") as f:
        for i in ideas:
            f.write(json.dumps(i, ensure_ascii=False) + "\n")
        for r in raw_log:
            f.write(json.dumps({"raw": r}, ensure_ascii=False) + "\n")
    cols = ["role", "repeat", "hypothesis", "prediction", "dup_of", "near_tested", "testable",
            "new", "specific", "interest", "predicted_verdict", "confidence", "worth_testing"]
    with open(os.path.join(out, "ideas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in ideas:
            c = i.get("check") or {}
            w.writerow([i["role"], i["repeat"], i["hypothesis"], i["prediction"], i["dup_of"],
                        i["near_tested"], c.get("testable"), c.get("new"), c.get("specific"),
                        c.get("interest"), c.get("predicted_verdict"), c.get("confidence"),
                        bool(worth_testing(i))])
    with open(os.path.join(out, "queue.json"), "w", encoding="utf-8") as f:
        json.dump([{"hypothesis": i["hypothesis"], "prediction": i["prediction"],
                    "role": i["role"], "sources": i.get("sources", []),
                    "checker_predicts": i["check"]["predicted_verdict"],
                    "checker_confidence": i["check"]["confidence"]} for i in queue(ideas)],
                  f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summarize(ideas, info, failed))
    print(f"\n{len(queue(ideas))} ideas worth testing. Results in {out}")


if __name__ == "__main__":
    main()
