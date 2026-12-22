"""Tasks: one folder per problem the agents can work on.

tasks/<name>/
  task.json         name, title, files to copy into each run folder (som_core.py brings
                    its compiled library along), lab module, eval set, research angles
                    for the library search. "base": everything that is missing here comes
                    from that task (not its eval set). "improve": the rules of step 10
                    (scale of the features, folder in results/, sets and seeds of one look)
  context.md        what every agent knows about the experiment (baseline, results)
  findings.md       (optional) what the team has already found out. Shown to
                    researchers, checker and coder, but NOT in evals: it holds
                    answers to some eval items
  api.md            the lab module's functions, as the coder sees them
  coder_notes.md    task rules for the coder (baseline check, timings, pitfalls)
  vision_notes.md   (optional) plot rules for this task
  review_notes.md   (optional) extra checks for the reviewer

Usage:
  from tasks import load_task
  t = load_task("som_iris")
  t.context, t.full_context (context + findings), t.api, t.files, t.coder_notes ...
"""
import json
import os
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Task:
    name: str
    title: str
    dir: str
    context: str
    api: str
    coder_notes: str = ""
    vision_notes: str = ""
    review_notes: str = ""
    files: list = field(default_factory=list)       # absolute paths
    lab_module: str = ""
    evals: str = ""                                  # absolute path or ""
    research_angles: list = field(default_factory=list)
    findings: str = ""
    improve: dict = field(default_factory=dict)

    @property
    def full_context(self):
        """Context plus the established findings (never use it to score answers)."""
        return self.context.rstrip() + ("\n\n" + self.findings.strip() if self.findings.strip() else "") + "\n"


def list_tasks():
    return sorted(d for d in os.listdir(HERE)
                  if os.path.isfile(os.path.join(HERE, d, "task.json")))


def _read(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8") as f:
        return f.read()


def load_task(name="som_iris"):
    d = os.path.join(HERE, name)
    if not os.path.isfile(os.path.join(d, "task.json")):
        raise SystemExit(f"Unknown task '{name}'. Available: {', '.join(list_tasks())}")
    meta = json.loads(_read(d, "task.json"))
    base = os.path.join(HERE, meta["base"]) if meta.get("base") else d
    if base != d:
        meta = {**json.loads(_read(base, "task.json")), "evals": "", **meta}
    files = [os.path.normpath(os.path.join(d, p)) for p in meta.get("files", [])]
    missing = [p for p in files if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"Task '{name}' lists files that do not exist: {missing}")
    if any(os.path.basename(p) == "som_core.py" for p in files):
        import som_core                       # run folders also get the compiled loops, if any
        so = som_core.library_path()
        files += [so] if so else []
    ev = meta.get("evals", "")

    def text(name):
        return _read(d, name) or _read(base, name)
    return Task(name=meta["name"], title=meta.get("title", name), dir=d,
                context=text("context.md"), api=text("api.md"),
                coder_notes=text("coder_notes.md"), vision_notes=text("vision_notes.md"),
                review_notes=text("review_notes.md"), files=files,
                lab_module=meta.get("lab_module", ""),
                evals=os.path.normpath(os.path.join(d, ev)) if ev else "",
                research_angles=meta.get("research_angles", []),
                findings=text("findings.md"), improve=meta.get("improve", {}))
