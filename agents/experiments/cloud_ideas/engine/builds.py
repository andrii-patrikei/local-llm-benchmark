"""Second test: the first four ideas of Opus (only their texts) are built by another model. Same bases, same numbers, so the same fresh seeds."""
import json, os, shutil, subprocess, sys
sys.path.insert(0, "/home/claude/race/engine")
ROOT, OPUS = "/home/claude/race", "/home/claude/desks/opus"
ideas = [json.loads(x) for x in open(f"{OPUS}/proposals.jsonl")][:4]
base = {0: f"{ROOT}/loop/agents/results/improve_own/best.py", 1: f"{OPUS}/keep/accepted/idea_105.py", 2: f"{OPUS}/keep/accepted/idea_105.py", 3: f"{OPUS}/keep/accepted/idea_107.py"}
for n in sys.argv[1:]:
    home = f"/home/claude/desks/{n}"
    os.makedirs(home, exist_ok=True)
    with open(f"{home}/loop", "w") as f:
        f.write(f'#!/bin/bash\nexec python3 {ROOT}/engine/race.py {home} "$@"\n')
    os.chmod(f"{home}/loop", 0o755)
    subprocess.run([sys.executable, f"{ROOT}/engine/race.py", home, "--do", "session", "0"], check=True)
    st = json.load(open(f"{home}/state.json"))
    st.update(limit=0, queue=[{**{k: i[k] for k in ("title", "change", "why", "part", "principle", "role", "team")}, "by": "opus, built by " + n, "base": open(base[k]).read()} for k, i in enumerate(ideas)])
    json.dump(st, open(f"{home}/state.json", "w"), indent=1)
    print(home, len(st["queue"]), "ideas to build")
