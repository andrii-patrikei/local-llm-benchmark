"""Expert roles for step 10: who has the ideas, and does the role matter?

A role is a file in prompts/experts/: a field and five or six of its principles, in our own
words. Its group is the field: bio, math, phys, arch, lit, or general (the control: no field).

Studies on role prompts say two things: a role does not make a model know more, but many
different roles make its ideas more different from each other. Here it is measured on our own
problem, with the judge of step 10:

- The teams take turns, so nobody profits from an easy hour (the best method gets harder to
  beat with time). The general writer always takes part and gets more turns than each team,
  because every team is compared with it. The next block goes on with those who had few turns.
- The general writer works in the same way, only without a field.
- The agent that builds an idea is not told which role it came from.
- The measure is fixed in advance: the share of built ideas that are "hits", better than the
  best method on the search seeds and again on up to 20 fresh seeds by more than two standard
  errors. An idea without any effect passes in 1 of 100 cases (with five seeds and one standard
  error, as in the first night, in 8 of 100). Kept ideas (three standard errors) are the prize,
  but too rare to compare roles with.
- The moments of the verdict are fixed too: after 300 and after 600 built ideas, whatever the
  number of blocks (verdict). Whoever looks after every block finds a difference sooner or later.

Teams for step10_improve.py --roles (comma separated):
  all          the five fields, one team each; the members of a field take turns
  bio          one team, its members take turns       bio:each   every biologist is a team
  bio_cells    one role as a team                     bio:name   only the name of the role,
                                                                 without its principles
  python roles.py          # the roles
  python roles.py --plan   # what 300 and 600 ideas can show, and what not
"""
import argparse
import os
import random
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "prompts", "experts")
FIELDS = {"bio": "biology", "math": "mathematics", "phys": "physics", "arch": "architecture", "lit": "literature"}
PARTS = ("features", "distance", "training", "links", "groups", "voting", "placing")     # as in prompts/ideas_v3.md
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
    """Random order inside a round; the members of a team rotate from round to round. `used` counts
    the turns of earlier blocks, {role: turns}: who had the fewest goes first."""

    def __init__(self, team_dict, seed=0, used=None):
        self.rng, self.round, self.share = random.Random(seed), [], shares(team_dict)
        self.members = {name: sorted(self.rng.sample(m, len(m)), key=lambda r: (used or {}).get(r["name"], 0)) for name, m in team_dict.items()}

    def next(self):
        if not self.round:
            self.round = [n for n, k in self.share.items() for _ in range(k)]
            self.rng.shuffle(self.round)
        team = self.round.pop()
        self.members[team].append(self.members[team].pop(0))
        return team, self.members[team][-1]


# comparison ---------------------------------------------------------------------------
LOOKS = ((300, 0.01), (600, 0.045))                 # built ideas, and how small p has to be there


def is_hit(h, z=2):
    f = h.get("fresh")
    return bool(f) and f["diff"] > z * f["se"]


def fisher(a, n, b, m):
    """Two-sided exact test: a of n against b of m."""
    k, total = a + b, comb(n + m, a + b)
    p = [comb(n, i) * comb(m, k - i) / total for i in range(max(0, k - m), min(k, n) + 1)]
    mine = comb(n, a) * comb(m, b) / total
    return min(1.0, sum(x for x in p if x <= mine * (1 + 1e-9)))


def judge(a, n, b, m, look):
    """'better', 'worse', 'stop' (no lead after the first look), 'open' or 'none' for a of n against b of m hits."""
    if fisher(a, n, b, m) < LOOKS[look][1]:
        return "better" if a * m > b * n else "worse"
    return "none" if look == len(LOOKS) - 1 else "open" if a * m > b * n else "stop"


def verdict(rows):
    """(is it decided?, what to say) for the experts together against the general writer. The rules
    were fixed on Dec 22, 2026, before the first block. If there is no difference, they claim one in
    at most 4 of 100 cases (python roles.py --plan)."""
    said = ""
    for look, (n, _) in enumerate(LOOKS):
        if len(rows) < n:
            return False, f"{said}{len(rows)} of {n} ideas are built. {'Still open.' if said else 'No verdict yet.'}"
        experts, general = ([h for h in rows[:n] if (h["team"] == CONTROL) == c] for c in (False, True))
        a, b = sum(map(is_hit, experts)), sum(map(is_hit, general))
        if not experts or not general:
            return False, "There is nobody to compare with."
        said += (f"After {n} ideas: {a} hits in {len(experts)} ideas of the experts ({a / len(experts):.1%}), {b} in {len(general)} of the general writer "
                 f"({b / len(general):.1%}), p = {fisher(a, len(experts), b, len(general)):.3f}. ")
        result = judge(a, len(experts), b, len(general), look)
        if result != "open":
            return True, said + {"better": "The experts are better.", "worse": "The general writer is better.", "none": "No clear difference.",
                                 "stop": "The experts are not ahead, so more blocks are not worth it."}[result]


def table(rows, proposals=(), key="team"):
    """Markdown lines: what every team (or role, or part of the method) brought. Empty without roles."""
    rows, proposals = [h for h in rows if h.get(key) and h.get("team")], [p for p in proposals if p.get(key)]
    who = lambda n: (lambda x: x[key] != CONTROL) if n == "all experts" else (lambda x: x[key] == n)     # noqa: E731
    names = {x[key] for x in rows + proposals}
    if not names:
        return []
    names |= {"all experts"} if key == "team" and len(names - {CONTROL}) > 1 else set()
    stats = []
    for n in names:
        sel, own = list(filter(who(n), rows)), list(filter(who(n), proposals))
        gain = [100 * (h["search"] - h["search_best"]) for h in sel if h.get("search") is not None]
        hits = sum(map(is_hit, sel))
        stats.append((hits / len(sel) if sel else -1, n, f"| {n} | {len(own) or len(sel)} | {sum(q['status'] in ('repeat', 'twin') for q in own)} | "
                      f"{sum(q['status'] == 'skipped' for q in own)} | {len(sel)} | "
                      + (f"**{hits}** ({hits / len(sel):.0%})" if sel else "") + f" | {sum(h.get('accepted', False) for h in sel)} | "
                      + (f"{sum(gain) / len(gain):+.2f} | {max(gain):+.2f} |" if gain else " | |")))
    few = min(sum(h[key] == n for h in rows) for n in names - {"all experts"})
    return [f"| {key.capitalize()} | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |", "|---|---|---|---|---|---|---|---|---|",
            *[s[2] for s in sorted(stats, key=lambda s: (-s[0], s[1]))],
            *(["", f"Do not rank yet: one {key} has only {few} built ideas."] if few < 100 else [])]


NOTE = ("Hit: better than the best method of that moment on the search seeds, and again on up to 20 fresh seeds by more than two standard "
        "errors. An idea without any effect passes in 1 of 100 cases. Gains are points on the search seeds.")
RULES = (f"The verdict comes after {LOOKS[0][0]} and, if it is still open, after {LOOKS[1][0]} built ideas. After {LOOKS[0][0]}: p below {LOOKS[0][1]} decides, and "
         f"without a lead of the experts the test ends. After {LOOKS[1][0]}: p below {LOOKS[1][1]}. Until then no p is shown, because whoever looks after every block "
         "finds a difference sooner or later. These rules were fixed before the first block.")


def so_far(rows, proposals=(), per_hour=0):
    """All blocks together as Markdown lines (the third line says where we stand). Empty without roles."""
    rows = [h for h in rows if h.get("team")]
    if not rows:
        return []
    decided, text = verdict(rows)
    if not decided and per_hour:
        text += f" About {(next(n for n, _ in LOOKS if len(rows) < n) - len(rows)) / per_hour:.1f} more hours."
    return ["# Experts against the general writer, all blocks together", "", f"**{text}**", "",
            *(x for key in ("team", "role", "part") for x in [*table(rows, proposals, key), ""]), NOTE, "", RULES]


def chances(p0, p1, k=5, tries=2000, seed=1):
    """If the general writer hits p0 and the experts p1: (seen after the first look, stopped there
    without a lead, seen in the end), as shares of many imagined tests with k teams."""
    r, done, seen = random.Random(seed), {}, [0, 0, 0]
    turns = k + max(1, round(k ** 0.5))
    for _ in range(tries):
        a = n = b = m = 0
        for look, (ideas, _) in enumerate(LOOKS):
            n2 = round(ideas * k / turns)
            a, b = a + sum(r.random() < p1 for _ in range(n2 - n)), b + sum(r.random() < p0 for _ in range(ideas - n2 - m))
            n, m = n2, ideas - n2
            key = a, b, look
            if key not in done:
                done[key] = judge(a, n, b, m, look)
            if done[key] != "open":
                seen[0] += done[key] in ("better", "worse") and look == 0
                seen[1] += done[key] == "stop"
                seen[2] += done[key] in ("better", "worse")
                break
    return tuple(x / tries for x in seen)


def plan(p0=0.04, rates=(0.04, 0.08, 0.10, 0.12, 0.15, 0.20), k=5):
    """Markdown lines: what the test can show."""
    L = [f"{k} teams and the general writer, who hits {p0:.0%} of his ideas.", "",
         f"| The experts really hit | Seen after {LOOKS[0][0]} ideas | Stopped after {LOOKS[0][0]}, no lead | Seen in the end |", "|---|---|---|---|"]
    return L + [f"| {p:.0%}{' (no difference)' if p == p0 else ''} | " + " | ".join(f"{x:.0%}" for x in chances(p0, p, k)) + " |" for p in rates]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true", help="which differences can the two looks show?")
    ap.add_argument("--teams", type=int, default=5, help="with --plan: number of teams besides the general writer")
    ap.add_argument("--hits", type=float, default=0.04, help="with --plan: share of hits of the general writer")
    a = ap.parse_args()
    if a.plan:
        return print("\n".join(plan(a.hits, k=a.teams)))
    for g, title in {CONTROL: "no field (control)", **FIELDS}.items():
        print(f"\n{g}: {title}")
        for r in load().values():
            if r["group"] == g:
                print(f"  {r['name']:22s} {r['title']}")


if __name__ == "__main__":
    main()
