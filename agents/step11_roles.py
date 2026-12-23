"""Step 11: do expert roles help? Two quick tests before hours are spent on them.

  write   Who has more different ideas: the general writer, or 21 experts who take turns? And
          does the text of a role matter, or is its name enough? Every side gets the same
          number of turns and sees its own list of earlier ideas, as in step 10. Nothing is
          built. Then the model looks at every idea again, without knowing the side, and marks
          those that are an earlier idea in other words.
  rate    Who can tell good ideas from bad ones? The ideas of the first night are built and
          measured. Every expert guesses their effect without seeing the results, and the
          general writer does the same just as often. The spread of its guesses shows what is
          only luck. If the experts together are good at it, they can choose what gets built.
  sieve   Can the guesses save work? The rule "do not build the third with the worst guesses" is tried
          on the ideas of the first night that the test `rate` did not use. If it passes, step 10
          uses it from then on (sieve.py).
  report  What the experts brought in step 10, all blocks together, and the verdict when it is
          due (rules in roles.py). Also written to results/improve_own/experts.md after every block.

  bash day.sh tests                             # both tests, one after the other
  python step11_roles.py write                  # about 15 minutes, needs only Qwen on the PC
  python step11_roles.py rate --task movement   # about 15 minutes, with the ideas of the first night
  python step11_roles.py sieve                  # about 5 minutes, day.sh does it before the next block
  python step11_roles.py report

Output: runs/roles/<time>_<test>/ with summary.md and every idea or guess.
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import roles
import sieve
import step10_improve as s10

HERE = os.path.dirname(os.path.abspath(__file__))
SIDES = {"general": "general writer", "names": "experts, only the name", "experts": "experts, full role"}


def model_ideas():
    """Ideas of the models from earlier runs, and the settings of the dice that were kept."""
    return [h for h in s10.read_history() if h["by"] != "dice" or h.get("accepted")]


def start(args):
    from llm import load_config
    from step6_ideas import make_model
    from tasks import load_task
    model = make_model(load_config(), "coder", False)
    if "error" in model.server_info():
        raise SystemExit("Cannot reach the coder server (Qwen on the PC, port 8081). Is it running?")
    folder = os.path.join(args.out, f"{dt.datetime.now():%Y%m%d-%H%M%S}_{args.test}")
    os.makedirs(folder)
    return model, load_task(s10.TASK), folder


def save(folder, name, text):
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        f.write(text)


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# write --------------------------------------------------------------------------------
def one_side(model, task, side, k, args, best, history):
    """One list of ideas. The experts have one turn each; the general writer gets as many."""
    everybody, own, out = roles.load(), [], []
    experts = [r for r in everybody.values() if r["group"] != roles.CONTROL]
    order = [everybody[roles.CONTROL]] * len(experts) if side == "general" else random.Random(k).sample(experts, len(experts))
    if side == "names":
        order = [{**r, "text": ""} for r in order]
    for turn, role in enumerate(order):
        try:
            new, old, view = s10.propose(model, args.batch, task, best["code"], best["mean"], history + own, 3500, role)
        except Exception as e:                              # one lost turn must not end the test
            print(f"[{side} {k}] {role['name']}: {str(e)[:150]}")
            continue
        for status, ideas in (("new", new), ("repeat", old)):
            out += [{"side": side, "round": k, "turn": turn, "role": role["name"], "group": role["group"], "status": status, **i, "view": view} for i in ideas]
        own += new
    print(f"[{side} {k}] {len(out)} ideas", flush=True)
    return out


def mark_twins(model, rows, history, jobs):
    """status 'twin' for an idea that is an earlier one in other words. The model does not see the side."""
    def look(i):
        r = rows[i]
        if r["status"] == "new":
            try:
                return s10.twin(model, r, history + [q for q in rows[:i] if (q["side"], q["round"]) == (r["side"], r["round"]) and q["status"] != "repeat"])
            except Exception as e:
                print(f"[twins] {str(e)[:150]}")
    with ThreadPoolExecutor(jobs) as pool:
        for r, old in zip(rows, pool.map(look, range(len(rows)))):
            if old:
                r.update(status="twin", twin_of=old["title"])
    return rows


def write_summary(rows, rounds):
    def line(name, sel):
        n = max(1, len(sel))
        k = {s: sum(r["status"] == s for r in sel) for s in ("new", "repeat", "twin")}
        return f"| {name} | {len(sel)} | {k['repeat']} | {k['twin']} | **{k['new']}** ({k['new'] / n:.0%}) |"
    L = ["| Who | Ideas | Word for word again | Same in other words | Really different |", "|---|---|---|---|---|"]
    for side, title in SIDES.items():
        sel = [r for r in rows if r["side"] == side]
        L.append(line(title, sel))
        if rounds > 1:
            L += [line(f"... list {k + 1}", [r for r in sel if r["round"] == k]) for k in range(rounds)]
    L += ["", "The lists of one side were written independently. If they differ as much as two sides do, the difference between these sides means nothing.", "",
          "| Part of the method | " + " | ".join(SIDES.values()) + " |", "|---|" + "---|" * len(SIDES)]
    for p in (*roles.PARTS, "other"):
        c = [sum(r.get("part") == p and r["side"] == s and r["status"] == "new" for r in rows) for s in SIDES]
        L += [f"| {p} | " + " | ".join(map(str, c)) + " |"] if p != "other" or any(c) else []
    L += ["", "| Expert | Ideas | Really different | Parts |", "|---|---|---|---|"]
    for name in sorted({r["role"] for r in rows if r["side"] == "experts"}):
        sel = [r for r in rows if r["role"] == name and r["side"] == "experts"]
        new = [r for r in sel if r["status"] == "new"]
        L.append(f"| {name} | {len(sel)} | {len(new)} | {', '.join(sorted({r.get('part', '') for r in new}))} |")
    return L


def write(args):
    model, task, folder = start(args)
    history = model_ideas()
    best = s10.read_best()
    best["mean"] = next((h["search"] for h in reversed(history) if h.get("accepted")), None) or s10.Judge(os.path.join(folder, "judge")).run(best["code"], s10.SEARCH_SEEDS)["mean"]
    jobs = [(side, k) for k in range(args.rounds) for side in SIDES]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = sum(pool.map(lambda j: one_side(model, task, *j, args, best, history), jobs), [])
    if not rows:
        raise SystemExit("No ideas came back.")
    mark_twins(model, rows, history, args.jobs)
    save(folder, "ideas.jsonl", jsonl(rows))
    L = ["# All ideas of the experts", ""]
    for r in sorted((r for r in rows if r["side"] == "experts"), key=lambda r: (r["role"], r["round"])):
        L += [f"**{r['role']}: {r['title']}** ({r.get('part')}{', ' + r['status'] if r['status'] != 'new' else ''}). {r['change']} *{r['why']}*", ""]
    save(folder, "ideas.md", "\n".join(L))
    text = [f"# Who has more different ideas? {os.path.basename(folder)}", "", f"{len(rows)} ideas, nothing was built. {len(history)} ideas had been tried before.", "",
            *write_summary(rows, args.rounds)]
    save(folder, "summary.md", "\n".join(text) + "\n")
    print("\n" + "\n".join(text) + f"\n\nThe ideas: {os.path.join(folder, 'ideas.md')}")


# rate ---------------------------------------------------------------------------------
def effect(h):
    """(lowest, highest) possible effect of a built idea in points, or None. An idea that the
    agent dropped after its own tests was worse, but nobody knows by how much."""
    if h.get("search") is not None:
        return (100 * (h["search"] - h["search_best"]),) * 2
    return (-100, 0) if s10.outcome(h).startswith("dropped") else None


def method_at(bar, history):
    """The code of the method that was the best when an idea had to beat `bar`."""
    near = [h for h in history if h.get("accepted") and abs(h["search"] - bar) < 0.0015]
    path = os.path.join(s10.KEEP, "accepted", f"idea_{near[-1]['id']:03d}.py") if near else ""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return s10.START


def pairs(ideas, margin=0.5):
    """W[i, j] = 1 if idea i was surely better than idea j: same method to beat, at least half a point apart."""
    e, bar = np.array([effect(h) for h in ideas], float), np.array([h["search_best"] for h in ideas])
    return ((e[:, None, 0] - e[None, :, 1] >= margin) & (bar[:, None] == bar[None])).astype(float)


def right_order(W, guess):
    """Share of the pairs that a list of guesses puts in the right order. 0.5 is guessing."""
    d = guess[:, None] - guess[None]
    return float((W * ((d > 1e-9) + 0.5 * (abs(d) <= 1e-9))).sum() / W.sum())


def interval(W, guess, tries=1000, seed=0):
    """90% interval: the same with ideas drawn again and again from the list."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(tries):
        k = rng.integers(0, len(guess), len(guess))
        if W[np.ix_(k, k)].sum():
            out.append(right_order(W[np.ix_(k, k)], guess[k]))
    return np.quantile(out, [0.05, 0.95])


def together(G):
    """The common guess of several raters: every rater on the same scale, then the mean."""
    G = np.where(np.isnan(G), np.nanmean(G, axis=1, keepdims=True), G)
    return np.mean((G - G.mean(1, keepdims=True)) / (G.std(1, keepdims=True) + 1e-9), axis=0)


def steady(W, G, splits=200, seed=0):
    """Talent or luck? The mean correlation, over the raters, between their success on one random half
    of the ideas and on the other. 0: those at the top were lucky. Close to 1: they are really better."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(splits):
        k = rng.permutation(G.shape[1])
        halves = [(W[np.ix_(h, h)], G[:, h]) for h in (k[:len(k) // 2], k[len(k) // 2:])]
        if all(w.sum() for w, _ in halves):
            x, y = (np.array([right_order(w, row) for row in g]) for w, g in halves)
            if x.std() > 0 and y.std() > 0:
                out.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(out)) if out else 0.0


def rate_summary(raters, G, ideas):
    """raters: list of roles, G: their guesses (raters x ideas), nan where one is missing."""
    W, full = pairs(ideas), np.where(np.isnan(G), np.nanmean(G, axis=1, keepdims=True), G)
    alone = np.array([right_order(W, g) for g in full])
    control = np.array([r["group"] == roles.CONTROL for r in raters])
    gains = np.array([roles.is_hit(h, 1) for h in ideas])                     # the first night had five fresh seeds only: one standard error

    def line(name, sel):
        g = together(G[sel])
        lo, hi = interval(W, g)
        top = np.argsort(-g, kind="stable")[:max(1, len(ideas) // 3)]
        return (f"| {name} | {sel.sum()} | {alone[sel].mean():.0%} ({alone[sel].min():.0%} to {alone[sel].max():.0%}) | **{right_order(W, g):.0%}** ({lo:.0%} to {hi:.0%}) | "
                f"{gains[top].sum()} of {gains.sum()} |")
    L = ["| Who | Raters | Each alone, mean (lowest to highest) | All together (90% interval) | Gains in the best third |", "|---|---|---|---|---|",
         line("general writer, again and again", control), line("experts", ~control)]
    for g, title in roles.FIELDS.items():
        sel = np.array([r["group"] == g for r in raters])
        L += [line(title, sel)] if sel.any() else []
    L += ["", f"Pairs in the right order: 50% is guessing, 100% is perfect. {int(W.sum())} pairs of {len(ideas)} ideas that differ by at least half a point. A gain: "
          "better again on fresh seeds, by more than one standard error. By luck a third of the gains are in the best third.", "",
          "| Expert | Pairs in the right order |", "|---|---|"]
    L += [f"| {raters[i]['name']} | {alone[i]:.0%} |" for i in np.argsort(-alone, kind="stable") if not control[i]]
    best = alone[~control].max(), alone[control].max()
    return L + ["", f"The best of the {(~control).sum()} experts: {best[0]:.0%}. The best of {control.sum()} guesses of the general writer, who is always the same: {best[1]:.0%}. "
                "Somebody is always at the top, also by luck.", "",
                f"**Talent or luck?** Are the experts who do well on one half of the ideas the same who do well on the other half? Correlation {steady(W, full[~control]):+.2f} "
                f"(general writer: {steady(W, full[control]):+.2f}). By luck alone it lies between -0.3 and +0.3, with real talents it is close to 1."]


def in_batches(ideas, history, size=sieve.BATCH):
    """[(accuracy to beat, text of the method to beat, up to 12 ideas)]: ideas are only compared if they had to beat the same method."""
    bars = {}
    for h in ideas:
        bars.setdefault(h["search_best"], []).append(h)
    return [(bar, s10.method_text(method_at(bar, history)), group[i:i + size]) for bar, group in bars.items() for i in range(0, len(group), size)]


def rate(args):
    history = model_ideas()
    ideas = [h for h in history if h["by"] != "dice" and effect(h)]
    ideas = random.Random(0).sample(ideas, min(args.ideas, len(ideas)))
    if len(ideas) < 20 or pairs(ideas).sum() < 50:
        raise SystemExit(f"Only {len(ideas)} built ideas in {os.path.relpath(s10.KEEP, HERE)}. The first night is there: --task movement")
    model, task, folder = start(args)
    batches = in_batches(ideas, history)
    everybody = roles.load()
    experts = [r for r in everybody.values() if r["group"] != roles.CONTROL]
    raters = experts + [everybody[roles.CONTROL]] * len(experts)
    print(f"{len(ideas)} ideas in {len(batches)} batches, {len(raters)} raters ...", flush=True)

    def work(job):
        k, (bar, method, batch) = job
        try:
            return k, {batch[i]["id"]: v for i, v in sieve.ask(model, task, raters[k], bar, method, batch).items()}
        except Exception as e:
            print(f"[rate] {raters[k]['name']}: {str(e)[:150]}")
            return k, {}
    # the same batch for all raters one after the other: the server reads its long part only once
    G, where = np.full((len(raters), len(ideas)), np.nan), {h["id"]: i for i, h in enumerate(ideas)}
    with ThreadPoolExecutor(args.jobs) as pool:
        for n, (k, got) in enumerate(pool.map(work, [(k, b) for b in batches for k in range(len(raters))]), 1):
            for i, v in got.items():
                G[k, where[i]] = v
            if n % 50 == 0:
                print(f"  {n} of {len(batches) * len(raters)} requests", flush=True)
    keep = np.isfinite(G).mean(1) > 0.5
    if not keep.any():
        raise SystemExit("The model gave no usable guesses.")
    raters, G = [r for r, ok in zip(raters, keep) if ok], G[keep]
    save(folder, "ratings.jsonl", jsonl({"rater": r["name"], "guess": {str(h["id"]): None if np.isnan(v) else v for h, v in zip(ideas, g)}} for r, g in zip(raters, G)))
    text = [f"# Who can tell good ideas from bad ones? {os.path.basename(folder)}", "",
            f"{len(ideas)} built ideas, {len(raters)} raters, {np.isfinite(G).mean():.0%} of the guesses usable.", "", *rate_summary(raters, G, ideas)]
    save(folder, "summary.md", "\n".join(text) + "\n")
    print("\n" + "\n".join(text) + f"\n\nSaved in {folder}")


# sieve --------------------------------------------------------------------------------
def rated_before():
    """The ideas that the test `rate` has used. They led to the rule, so they cannot prove it."""
    out = set()
    for folder in (os.path.join(HERE, "results", "roles"), os.path.join(HERE, "runs", "roles")):
        for p in glob.glob(os.path.join(folder, "*_rate", "ratings.jsonl")):
            with open(p, encoding="utf-8") as f:
                out |= {int(k) for x in f if x.strip() for k in json.loads(x)["guess"]}
    return out


def sieve_summary(ideas, skipped):
    """(Markdown lines, what sieve_check.json keeps)"""
    bad = [h for h in ideas if h["id"] in skipped]
    gains, lost = (sum(roles.is_hit(h, 1) for h in sel) for sel in (ideas, bad))
    p, share = sieve.by_luck(lost, gains, len(bad), len(ideas)), len(bad) / len(ideas)
    minutes = sum(h.get("minutes") or 0 for h in bad) / max(1e-9, sum(h.get("minutes") or 0 for h in ideas))
    L = ["| Ideas | Number | Failed | Better on the search seeds | Small gains |", "|---|---|---|---|---|",
         sieve.line("all", ideas, 1), sieve.line("the third with the worst guesses", bad, 1), "",
         f"By luck the skipped ideas would hold {gains * share:.1f} of the {gains} small gains (better again on five fresh seeds, by more than one standard error). They hold {lost}. "
         f"A blind sieve would lose so few in {p:.1%} of the cases. The limit was set before the test: 5%.", "",
         f"The skipped ideas took {minutes:.0%} of the building time.", "",
         "**Passed.** Step 10 uses the sieve from now on, and builds one of four skipped ideas anyway, as a control." if p < 0.05 else
         "**Not passed.** Step 10 goes on without the sieve."]
    return L, {"ideas": len(ideas), "skipped": len(bad), "gains": gains, "gains_lost": lost, "p": round(p, 5), "use": p < 0.05}


def sieve_test(args):
    s10.setup("movement")                                   # the first night: many ideas, all of them built
    history = model_ideas()
    old = rated_before()
    ideas = [h for h in history if h["by"] != "dice" and effect(h) and h["id"] not in old]
    if len(ideas) < 40:
        raise SystemExit(f"Only {len(ideas)} ideas are left that were built and not rated yet. That is too few for a check.")
    model, task, folder = start(args)
    batches, rng = in_batches(ideas, history), random.Random(1)
    people = [sieve.raters(rng) for _ in batches]
    print(f"{len(ideas)} ideas in {len(batches)} batches, five raters each ...", flush=True)

    def work(job):
        (bar, method, batch), five = job
        G = sieve.guesses(model, task, five, bar, method, batch)
        return batch, G, sieve.worst(G)
    skipped, rows = set(), []
    with ThreadPoolExecutor(args.jobs) as pool:
        for n, ((batch, G, bad), five) in enumerate(zip(pool.map(work, zip(batches, people)), people), 1):
            skipped |= {batch[i]["id"] for i in bad}
            rows += [{"idea": h["id"], "raters": [r["name"] for r in five], "guess": [None if np.isnan(v) else v for v in G[:, i]], "skipped": i in bad} for i, h in enumerate(batch)]
            print(f"  {n} of {len(batches)} batches", flush=True)
    if not skipped:
        raise SystemExit("The model gave no usable guesses.")
    save(folder, "ratings.jsonl", jsonl(rows))
    L, check = sieve_summary(ideas, skipped)
    text = [f"# Can guesses save work? {os.path.basename(folder)}", "", f"{len(ideas)} ideas of the first night that were not used to find the rule, five raters for each.", "", *L]
    save(folder, "summary.md", "\n".join(text) + "\n")
    os.makedirs(os.path.dirname(sieve.CHECK), exist_ok=True)
    with open(sieve.CHECK, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"date": dt.datetime.now().isoformat(timespec="seconds"), **check}, f, indent=1)
        f.write("\n")
    print("\n" + "\n".join(text) + f"\n\nSaved in {folder}")


def report(args):
    print("\n".join(s10.experts(os.path.join(HERE, "runs", "improve"))) or "No ideas with roles yet. First: bash day.sh")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("test", choices=["write", "rate", "sieve", "report"])
    ap.add_argument("--task", default="movement_own", help="whose ideas and which method: movement_own, or movement for the night of Dec 21")
    ap.add_argument("--rounds", type=int, default=2, help="write: independent lists per side")
    ap.add_argument("--batch", type=int, default=2, help="write: ideas per turn")
    ap.add_argument("--ideas", type=int, default=120, help="rate: at most so many ideas, drawn at random")
    ap.add_argument("--jobs", type=int, default=4, help="requests at the same time (Qwen has 4 slots)")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "roles"))
    args = ap.parse_args()
    if args.task != s10.TASK:
        s10.setup(args.task)
    try:
        {"write": write, "rate": rate, "sieve": sieve_test, "report": report}[args.test](args)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. This test is not saved, it has to start again.")


if __name__ == "__main__":
    main()
