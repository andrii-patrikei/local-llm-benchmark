"""Expert roles for step 10: who has the ideas, and does the role matter?

A role is a file in prompts/experts/: a field and five or six of its principles, in our own
words. Its group is the field: bio, math, phys, arch, lit, or general (the control: no field).

Studies on role prompts say two things: a role does not make a model know more, but many
different roles make its ideas more different from each other. Here it is measured on our own
problem, with the judge of step 10:

- The teams take turns, so nobody profits from an easy hour (the best method gets harder to
  beat during the night). The general writer always takes part and gets more turns than each
  team, because every team is compared with it.
- The general writer works in the same way, only without a field.
- The agent that builds an idea is not told which role it came from.
- The measure is fixed in advance: the share of built ideas that are "hits", better than the
  best method on the search seeds and again on fresh seeds by more than one standard error.
  Kept ideas (three standard errors) are the prize, but too rare to compare roles with.

Teams for step10_improve.py --roles (comma separated):
  all          the five fields, one team each; the members of a field take turns
  bio          one team, its members take turns       bio:each   every biologist is a team
  bio_cells    one role as a team                     bio:name   only the name of the role,
                                                                 without its principles
  python roles.py               # the roles
  python roles.py --plan 300    # what 300 ideas in a night can show, and what not
"""
import argparse
import os
import random
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "prompts", "experts")
FIELDS = {"bio": "biology", "math": "mathematics", "phys": "physics", "arch": "architecture", "lit": "literature"}
PARTS = ("features", "distance", "training", "links", "groups", "voting", "placing")     # as in prompts/ideas_v2.md
CONTROL = "general"


def load(folder=FOLDER):
    """{name: {name, title, group, source, text}}"""
    out = {}
    for f in sorted(os.listdir(folder)):
        if f.endswith(".md"):
            with open(os.path.join(folder, f), encoding="utf-8") as h:
                _, head, text = h.read().split("---\n", 2)
            out[f[:-3]] = {"name": f[:-3], "text": text.strip(), **dict(line.split(": ", 1) for line in head.strip().splitlines())}
    return out


def field_text(role):
    return f"YOUR FIELD: you are {'an' if role['title'][0] in 'aeiou' else 'a'} {role['title']}." + (f"\n{role['text']}" if role["text"] else "")


def teams(spec, roles=None):
    """{team: [roles]} from a spec such as 'bio:each,math'. The control is always the first team."""
    roles = roles or load()
    out = {CONTROL: [roles[CONTROL]]}
    for item in (",".join(FIELDS) if spec == "all" else spec).split(","):
        name, _, how = item.strip().partition(":")
        members = [r for r in roles.values() if name in (r["group"], r["name"])]
        if not members or how not in ("", "each", "name"):
            raise SystemExit(f"Unknown role '{item}'. Fields: {', '.join(FIELDS)}. Roles: {', '.join(roles)}")
        if how == "each":
            out.update({r["name"]: [r] for r in members})
        elif how == "name":
            out[name + " (name only)"] = [{**r, "text": ""} for r in members]
        else:
            out[name] = members
    return out


def shares(names):
    """Turns per round. One control against k teams is compared best with sqrt(k) turns for the control."""
    k = sum(n != CONTROL for n in names)
    return {n: max(1, round(k ** 0.5)) if n == CONTROL else 1 for n in names}


class Turns:
    """Random order inside a round; the members of a team rotate from round to round."""

    def __init__(self, team_dict, seed=0):
        self.rng, self.round, self.share = random.Random(seed), [], shares(team_dict)
        self.members = {name: self.rng.sample(m, len(m)) for name, m in team_dict.items()}

    def next(self):
        if not self.round:
            self.round = [n for n, k in self.share.items() for _ in range(k)]
            self.rng.shuffle(self.round)
        team = self.round.pop()
        self.members[team].append(self.members[team].pop(0))
        return team, self.members[team][-1]


# comparison ---------------------------------------------------------------------------
def is_hit(h):
    f = h.get("fresh")
    return bool(f) and f["diff"] > f["se"]


def fisher(a, n, b, m):
    """Two-sided exact test: a of n against b of m."""
    k, total = a + b, comb(n + m, a + b)
    p = [comb(n, i) * comb(m, k - i) / total for i in range(max(0, k - m), min(k, n) + 1)]
    mine = comb(n, a) * comb(m, b) / total
    return min(1.0, sum(x for x in p if x <= mine * (1 + 1e-9)))


def table(rows, proposals=(), key="team"):
    """Markdown lines: what every team (or role, or part of the method) brought. Empty without roles."""
    rows, proposals = [h for h in rows if h.get(key) and h.get("team")], [p for p in proposals if p.get(key)]
    who = lambda n: (lambda x: x[key] != CONTROL) if n == "all experts" else (lambda x: x[key] == n)     # noqa: E731
    names = {x[key] for x in rows + proposals}
    if not names:
        return []
    names |= {"all experts"} if key == "team" and len(names - {CONTROL}) > 1 else set()
    ref, stats = [h for h in rows if h[key] == CONTROL], []
    for n in names:
        sel, own = list(filter(who(n), rows)), list(filter(who(n), proposals))
        gain = [100 * (h["search"] - h["search_best"]) for h in sel if h.get("search") is not None]
        hits = sum(map(is_hit, sel))
        p = f"{fisher(hits, len(sel), sum(map(is_hit, ref)), len(ref)):.3f}" if min(len(ref), len(sel)) >= 20 and n != CONTROL else ""
        stats.append((hits / len(sel) if sel else -1, n, f"| {n} | {len(own) or len(sel)} | {sum(q['status'] == 'repeat' for q in own)} | {len(sel)} | "
                      + (f"**{hits}** ({hits / len(sel):.0%})" if sel else "") + f" | {sum(h.get('accepted', False) for h in sel)} | "
                      + (f"{sum(gain) / len(gain):+.2f} | {max(gain):+.2f}" if gain else " | ") + f" | {p} |"))
    few = min(sum(h[key] == n for h in rows) for n in names - {"all experts"})
    return [f"| {key.capitalize()} | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain | p |", "|---|---|---|---|---|---|---|---|---|",
            *[s[2] for s in sorted(stats, key=lambda s: (-s[0], s[1]))],
            *(["", f"Do not rank yet: one {key} has only {few} built ideas."] if few < 40 else [])]


NOTE = ("Hit: better than the best method of that moment on the search seeds, and again on fresh seeds by more than one standard "
        "error. Gains are points on the search seeds. p compares the hits with those of the general writer: below 0.05 counts for "
        "\"all experts\", below 0.01 for a single team, because several teams are compared. It is shown from 20 ideas on each side.")


def power(n, m, p0, p1, level, tries=3000, seed=1):
    """How often n ideas of a team and m of the control show a true difference between hit rates p1 and p0."""
    r, cache = random.Random(seed), {}
    for _ in range(tries):
        a, b = sum(r.random() < p1 for _ in range(n)), sum(r.random() < p0 for _ in range(m))
        cache[a, b] = cache.get((a, b), 0) + 1
    return sum(c for (a, b), c in cache.items() if fisher(a, n, b, m) < level) / tries


def plan(ideas, k=5, p0=0.1, rates=(0.15, 0.2, 0.25, 0.3, 0.4)):
    """Markdown lines: chances to see a difference with so many built ideas and k teams."""
    turns = k + max(1, round(k ** 0.5))
    one = ideas // turns
    general = ideas - k * one
    L = [f"{ideas} built ideas, {k} teams: {general} from the general writer, {one} from each team. The general writer hits {p0:.0%}.", "",
         "| True share of hits | Seen for all experts together | Seen for a single team |", "|---|---|---|"]
    return L + [f"| {p:.0%} | {power(k * one, general, p0, p, 0.05):.0%} | {power(one, general, p0, p, 0.01):.0%} |" for p in rates]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", type=int, default=0, metavar="IDEAS", help="which differences would so many built ideas show?")
    ap.add_argument("--teams", type=int, default=5, help="with --plan: number of teams besides the general writer")
    a = ap.parse_args()
    if a.plan:
        return print("\n".join(plan(a.plan, a.teams)))
    for g, title in {CONTROL: "no field (control)", **FIELDS}.items():
        print(f"\n{g}: {title}")
        for r in load().values():
            if r["group"] == g:
                print(f"  {r['name']:22s} {r['title']}")


if __name__ == "__main__":
    main()
