"""Step 5: the coder becomes an agent with tools.

Step 2 was a fixed workflow: Qwen wrote ONE script, our code ran it, done.
Here Qwen works in a loop and decides each step itself:

  Gemma proposes a hypothesis (same as step 2)
  Qwen gets 4 tools and a step limit:
      run_python(code)        run a script in the run folder, see output and errors
      search_library(query)   meaning-based search in the offline library (with --rag)
      read_file(name)         read a file in the run folder (som_lab.py, earlier scripts)
      submit_verdict(...)     final answer, ends the loop
      view_image(name)        look at a saved plot (with --vision; Qwen needs --mmproj)
  loop: Qwen picks a tool -> our code runs it -> the result goes back to Qwen
  then a reviewer (Qwen with prompts/reviewer_v1.md, no tools) checks every sentence of
  the verdict against the scripts and outputs; if it finds problems, Qwen gets one
  correction round (--fix-steps 4) and the new verdict is reviewed again.

Everything is logged: record.json (machine readable) and transcript.md (easy to read),
plus every script Qwen ran in scripts/.

Usage:
  python step5_agent.py --dry-run                       # no LLMs: tests the loop
  python step5_agent.py --role "physicist"
  python step5_agent.py --rag D:/LLMs/indexes/som_stats
  python step5_agent.py --hypothesis "A 4x4 grid gives higher purity than 8x5"   # skip Gemma

Safety: on the PC (Linux) scripts run in a bubblewrap sandbox (see sandbox.py):
read-only system, writes only in the run folder, no network, no home folder,
3 GB memory cap. On Windows there is no sandbox (a warning is printed).
Run this on the PC:  python sandbox.py   checks the sandbox first.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

import machine
from step2_one_hypothesis import RAG_HEADER, propose_hypothesis, slugify
from tasks import list_tasks, load_task

HERE = os.path.dirname(os.path.abspath(__file__))

AGENT_SYSTEM = """\
You are a careful scientific programmer. You test a hypothesis by running code,
using the tools you have. Work step by step:

1. Reproduce the baseline quickly (one short run) so you know the setup works.
2. Write a test for the hypothesis and run it. Read the output.
3. If the script fails or the result is unclear, fix it and run again.
4. When the numbers decide the question, call submit_verdict.

Rules:
- Scripts may use only the Python standard library, NumPy and som_lab.
  Prefer som_lab's functions. If som_lab lacks an option you need (for example
  a different weight initialisation), you may write a small modified training
  function in your script; say so in the evidence.
- Each script must finish in under {timeout} seconds (one training run is about 0.3 s).
- Use fixed seeds. For a general claim use several seeds (5 or more).
- Print the numbers you decide on. Never invent numbers: every number in your
  verdict must appear in the output of a run_python call.
- If the hypothesis is vague, test the most reasonable reading (or a few readings)
  and say which reading you used.
- You have at most {max_steps} tool calls. Do not waste them.
- No plots, no network, no installs, no files outside the current folder.
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Run a Python script in the working folder (the task's lab module "
                       "and data files are there). Returns exit code, stdout and stderr "
                       "(long output is cut in the middle).",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "the complete Python script"},
            "purpose": {"type": "string", "description": "one line: what this run checks"}},
            "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "search_library",
        "description": "Search the offline library (Wikipedia, Stack Overflow, Stack Exchange, papers, "
                       "library docs). Returns short passages. Use it for background, methods "
                       "and API questions, not for this experiment's numbers.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file in the working folder, e.g. the lab module or "
                       "scripts/step01.py. Long files are cut.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "view_image",
        "description": "Look at a PNG or JPG you saved in the working folder (e.g. a plot). "
                       "The image is shown to you in the next message.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "e.g. plots/umatrix.png"}},
            "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "submit_verdict",
        "description": "Give the final verdict. This ends the task.",
        "parameters": {"type": "object", "properties": {
            "verdict": {"type": "string",
                        "enum": ["SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE"]},
            "parts": {"type": "array", "description": "one entry per part of the hypothesis",
                      "items": {"type": "object", "properties": {
                          "part": {"type": "string"},
                          "holds": {"type": "string", "enum": ["yes", "no", "partly"]},
                          "evidence": {"type": "string"}}}},
            "evidence": {"type": "string",
                         "description": "one or two sentences with the key numbers"},
            "reading": {"type": "string",
                        "description": "how you interpreted the hypothesis"},
            "not_tested": {"type": "string",
                           "description": "what you did not check"},
            "figure_notes": {"type": "string",
                             "description": "figures you made and what you saw in them"},
            "numbers": {"type": "object", "description": "the key numbers"}},
            "required": ["verdict", "evidence"]}}},
]

MAX_TOOL_OUTPUT = 4000   # characters of tool output sent back to the model
MAX_FILE_OUTPUT = 20000  # read_file: a lab module must fit whole (8,000 cut a hole into som_lab.py)
DEFAULT_PROMPT = os.path.join(HERE, "prompts", "coder_agent_v6.3.md")

VISION_ADDON = """
Plots (this run has view_image):
- Make a plot when it helps decide or explain the result. Use matplotlib (no screen:
  it saves files only). Save PNGs in plots/, at most about 600 px wide
  (e.g. figsize=(6, 4), dpi=100).
- If llm_tools is installed: grid_imshow(ax, values, origin="lower") for grids and
  images, jitter_in_cells(cells, rng) for points that share a grid cell, and
  check_figure(fig) right before every savefig; fix every problem it lists.
- Every colour must be explained by a legend or colour bar, including empty and
  mixed cells. Put legends outside the data area: fig.legend(loc="outside lower
  center") with constrained_layout=True. Use the same axis numbering in every panel.
- Never let one value hide another: show mixed cells as mixed (their own colour,
  or plot the samples with jitter_in_cells), and empty cells as empty.
- Write down the array layout you plot (which index is the row, and with
  origin="lower" row 0 is at the bottom). Say which way up your text grids are.
- After EVERY view_image, describe the image in 2 to 3 lines in your reply: what it
  shows, whether it matches your printed numbers, and any problem (missing or
  unclear legend, hidden values, wrong orientation, unreadable labels). If there is
  a problem, fix the script, save the PNG again and view the new one.
- In submit_verdict, fill figure_notes: each figure you made and what you saw in it.
- Numbers decide the verdict; a plot only supports them.
"""


def load_system_prompt(path, timeout, max_steps, task=None):
    """System prompt from a file ({timeout} and {max_steps} are filled in), or the
    short built-in one if path is "builtin". Returns (text, name, sha256 prefix)."""
    import hashlib
    if path == "builtin":
        text, name = AGENT_SYSTEM, "builtin"
    else:
        with open(path, encoding="utf-8") as f:
            text, name = f.read(), os.path.basename(path)
    text = text.replace("{timeout}", str(timeout)).replace("{max_steps}", str(max_steps))
    if task is not None and "task notes" in text.lower() and task.coder_notes.strip():
        text += f"\nTask notes ({task.title}):\n{task.coder_notes.strip()}\n"
    return text, name, hashlib.sha256(text.encode()).hexdigest()[:12]


# Tools --------------------------------------------------------------------------
def cut(text, limit=MAX_TOOL_OUTPUT):
    """Keep the start and the end of long text (errors and results are usually there)."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 5
    return text[:head] + f"\n... [{len(text) - limit} characters cut] ...\n" + text[-(limit - head):]


class Toolbox:
    def __init__(self, run_dir, timeout, rag=None, rag_k=4, sandbox_mode="none",
                 max_gb=3, vision=False, threads=2):
        self.run_dir = run_dir
        self.timeout = timeout
        self.rag = rag
        self.rag_k = rag_k
        self.sandbox_mode = sandbox_mode
        self.max_gb = max_gb
        self.vision = vision
        self.threads = threads
        self.pending_images = []     # images to show the model after this turn's tool results
        self.n_scripts = 0
        os.makedirs(os.path.join(run_dir, "scripts"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "tmp"), exist_ok=True)

    def available(self):
        out = []
        for t in TOOLS:
            n = t["function"]["name"]
            if n == "search_library" and not self.rag:
                continue
            if n == "view_image" and not self.vision:
                continue
            out.append(t)
        return out

    def view_image(self, name):
        import base64
        root = os.path.realpath(self.run_dir)
        path = os.path.realpath(os.path.join(root, name))
        if not path.startswith(root + os.sep) or not os.path.isfile(path):
            return "No such image in the working folder.", {"error": "missing"}
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            return "Only .png or .jpg images.", {"error": "type"}
        size = os.path.getsize(path)
        if size > 1_500_000:
            return (f"Image is {size // 1000} KB; save it smaller (at most about 600 px, "
                    "dpi 80) and try again."), {"error": "too big"}
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        self.pending_images.append((name, f"data:{mime};base64,{data}"))
        return f"Image {name} ({size // 1000} KB) is attached in the next message.", {"image": name}

    def run_python(self, code, purpose=""):
        self.n_scripts += 1
        name = f"scripts/step{self.n_scripts:02d}.py"
        with open(os.path.join(self.run_dir, name), "w", encoding="utf-8") as f:
            f.write(code)
        import sandbox
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.path.realpath(self.run_dir),   # "import som_lab" from scripts/
                   SOM_THREADS=str(self.threads))
        start = time.time()
        rc, out, err = sandbox.run([sys.executable, name], self.run_dir, self.sandbox_mode,
                                   self.timeout, env=env, max_gb=self.max_gb)
        secs = round(time.time() - start, 2)
        with open(os.path.join(self.run_dir, name[:-3] + "_output.txt"), "w",
                  encoding="utf-8") as f:
            f.write(f"exit code: {rc}\n--- stdout ---\n{out}\n--- stderr ---\n{err}")
        text = f"script: {name}\nexit code: {rc}   time: {secs} s\n--- stdout ---\n{cut(out)}"
        if err.strip():
            text += f"\n--- stderr ---\n{cut(err, 2000)}"
        return text, {"script": name, "exit_code": rc, "seconds": secs}

    def search_library(self, query):
        if not self.rag:
            return "search_library is not available in this run.", {}
        from rag.index import format_hits
        if getattr(self.rag, "search", None) and not isinstance(self.rag, tuple):
            hits = self.rag.search(query, k=self.rag_k)          # big ZIMs + reranker
            info = {"titles": [h["title"] for h in hits],
                    "sources": [h["zim"] for h in hits], **getattr(self.rag, "last", {})}
        else:
            index, embedder = self.rag                          # small embedding index
            hits = index.search(embedder.embed_query(query), k=self.rag_k)
            info = {"titles": [h["title"] for h in hits]}
        if not hits:
            return "No passages found. Try other words (short keyword queries work best).", info
        return RAG_HEADER + "\n" + format_hits(hits), info

    def read_file(self, name):
        root = os.path.realpath(self.run_dir)
        path = os.path.realpath(os.path.join(root, name))
        if not path.startswith(root + os.sep):
            return "Not allowed: only files inside the working folder.", {}
        if not os.path.isfile(path):
            files = sorted(os.path.relpath(os.path.join(d, f), root)
                           for d, _, fs in os.walk(root) for f in fs)
            return "No such file. Files here: " + ", ".join(files), {}
        with open(path, encoding="utf-8", errors="replace") as f:
            return cut(f.read(), MAX_FILE_OUTPUT), {"file": name}

    def call(self, name, arguments_text):
        """Run one tool call. Returns (text for the model, small log dict)."""
        try:
            args = json.loads(arguments_text) if arguments_text else {}
        except json.JSONDecodeError as e:
            return f"Your arguments were not valid JSON ({e}). Try again.", {"error": "bad json"}
        try:
            if name == "run_python":
                return self.run_python(args.get("code", ""), args.get("purpose", ""))
            if name == "search_library":
                return self.search_library(args.get("query", ""))
            if name == "read_file":
                return self.read_file(args.get("name", ""))
            if name == "view_image" and self.vision:
                return self.view_image(args.get("name", ""))
        except Exception as e:          # a tool must never crash the loop
            return f"Tool error: {e}", {"error": str(e)}
        return f"Unknown tool '{name}'.", {"error": "unknown tool"}


# The loop -----------------------------------------------------------------------
def task_intro(task, findings=True):
    return f"{task.api}\n{task.full_context if findings else task.context}"


def agent_loop(coder, hyp, box, max_steps, system, log, messages=None, first_turn=1,
               intro=None, max_context=0):
    """Let the coder work until it submits a verdict or runs out of steps.
    With messages given, it continues that conversation (used for the correction round)."""
    if messages is None:
        intro = intro if intro is not None else task_intro(load_task("som_iris"))
        task = (f"{intro}\nHypothesis to test:\n"
                f"{json.dumps(hyp, indent=2, ensure_ascii=False)}")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
        log(f"## Task\n\n**Hypothesis:** {hyp.get('hypothesis')}\n\n"
            f"**Prediction:** {hyp.get('prediction', '')}\n")
    tools = box.available()
    steps, verdict, nudges = [], None, 0
    tool_calls_used = 0

    context_used = 0                               # prompt + answer tokens of the last turn
    for turn in range(first_turn, first_turn + max_steps + 3):   # spare turns for nudges
        over_budget = bool(max_context) and context_used >= max_context
        last_chance = tool_calls_used >= max_steps or over_budget
        if last_chance:
            why = (f"Context budget reached ({context_used} of {max_context} tokens)"
                   if over_budget else "Step limit reached")
            messages.append({"role": "user", "content":
                             f"{why}. Call submit_verdict now with what you have "
                             "(INCONCLUSIVE if the numbers do not decide it)."})
            if over_budget:
                log(f"_Context budget reached: {context_used} tokens._\n")
        print(f"[agent] turn {turn} ...", end=" ", flush=True)
        r = coder.chat_tools(messages, tools)
        messages.append(r["message"])
        context_used = r["prompt_tokens"] + r["completion_tokens"]
        step = {"turn": turn, "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"], "seconds": r["seconds"],
                "thinking_chars": len(r["thinking"]), "said": r["answer"][:2000],
                "tools": []}
        print(f"{r['completion_tokens']} tokens, {r['seconds']} s, context {context_used}")
        log(f"## Turn {turn}  ({r['completion_tokens']} tokens, {r['seconds']} s)\n")
        if r["answer"]:
            log(f"Qwen says: {r['answer'][:1500]}\n")

        if not r["tool_calls"]:
            steps.append(step)
            nudges += 1
            if nudges > 2:
                log("_No tool call after 3 reminders; stopping._\n")
                break
            messages.append({"role": "user", "content":
                             "Please use a tool. When the numbers decide the question, "
                             "call submit_verdict."})
            continue

        for c in r["tool_calls"]:
            if c["name"] == "submit_verdict":
                try:
                    verdict = json.loads(c["arguments_text"])
                except json.JSONDecodeError:
                    verdict = {"verdict": "BAD_VERDICT", "raw": c["arguments_text"]}
                step["tools"].append({"tool": "submit_verdict", "args": verdict})
                log(f"**submit_verdict:** `{verdict.get('verdict')}`. "
                    f"{verdict.get('evidence', '')}\n")
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": "Verdict received."})
                break
            tool_calls_used += 1
            text, info = box.call(c["name"], c["arguments_text"])
            try:
                shown_args = json.loads(c["arguments_text"])
            except json.JSONDecodeError:
                shown_args = {"raw": c["arguments_text"][:500]}
            step["tools"].append({"tool": c["name"], "info": info,
                                  "args": {k: (v if k != "code" else f"<{len(v)} chars>")
                                           for k, v in shown_args.items()}
                                  if isinstance(shown_args, dict) else shown_args})
            print(f"   -> {c['name']}" + (f" ({shown_args.get('purpose', '')})"
                                          if isinstance(shown_args, dict) and shown_args.get("purpose") else "")
                  + (f": exit {info.get('exit_code')}, {info.get('seconds')} s"
                     if "script" in info else "")
                  + (f": {info['error']}" if "error" in info else ""))
            if c["name"] == "run_python" and isinstance(shown_args, dict):
                log(f"**run_python** ({shown_args.get('purpose', '')}):\n\n"
                    f"```python\n{shown_args.get('code', '')}\n```\n\n"
                    f"```\n{text}\n```\n")
            else:
                log(f"**{c['name']}** {json.dumps(shown_args, ensure_ascii=False)[:300]}\n\n"
                    f"```\n{text[:1500]}\n```\n")
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
        for img_name, url in box.pending_images:
            messages.append({"role": "user", "content": [
                {"type": "text", "text": f"Image {img_name}:"},
                {"type": "image_url", "image_url": {"url": url}}]})
            log(f"_(image {img_name} shown to the model)_\n")
        box.pending_images = []
        steps.append(step)
        if verdict or last_chance:
            break

    return verdict, steps, messages


# Code check ----------------------------------------------------------------------
def consistency_issues(verdict):
    """Rules that code can check with certainty: the verdict must agree with the
    agent's own parts list. Returns major issues in the reviewer's format."""
    if not isinstance(verdict, dict):
        return []
    v = verdict.get("verdict")
    parts = [p for p in verdict.get("parts") or [] if isinstance(p, dict)]
    holds = [str(p.get("holds", "")).lower() for p in parts]
    if not holds:
        return []
    not_yes = [p.get("part", "?") for p, h in zip(parts, holds) if h != "yes"]
    problem = None
    if v == "SUPPORTED" and not_yes:
        problem = (f"verdict SUPPORTED, but your own parts list says these parts do not fully "
                   f"hold: {not_yes}. SUPPORTED means every part holds.")
    elif v == "REJECTED" and all(h == "yes" for h in holds):
        problem = "verdict REJECTED, but your own parts list says every part holds."
    elif v == "PARTLY_SUPPORTED" and all(h == "yes" for h in holds):
        problem = "verdict PARTLY_SUPPORTED, but your own parts list says every part holds."
    elif v == "PARTLY_SUPPORTED" and all(h == "no" for h in holds):
        problem = "verdict PARTLY_SUPPORTED, but your own parts list says no part holds."
    if not problem:
        return []
    return [{"claim": f"verdict {v}", "problem": problem,
             "evidence": "parts: " + json.dumps(parts, ensure_ascii=False)[:400],
             "severity": "major", "source": "code check"}]


def add_code_check(rev, verdict, log):
    """Merge the code check into a review (or make a review from it)."""
    auto = consistency_issues(verdict)
    if not auto:
        return rev
    for i in auto:
        print(f"[code check] major: {i['problem'][:160]}")
        log(f"**Code check:** [major] {i['problem']}\n")
    rev = dict(rev or {"issues": []})
    rev["issues"] = list(rev.get("issues") or []) + auto
    rev["status"] = "CORRECTIONS"
    rev["verdict_ok"] = False
    return rev


# Reviewer ------------------------------------------------------------------------
REVIEW_PROMPT = os.path.join(HERE, "prompts", "reviewer_v3.md")


def review_material(hyp, verdict, run_dir, max_code=4000, max_out=3000):
    """Everything the reviewer reads: hypothesis, each script + output, the verdict."""
    import glob
    parts = [f"HYPOTHESIS:\n{json.dumps(hyp, indent=2, ensure_ascii=False)}\n"]
    for py in sorted(glob.glob(os.path.join(run_dir, "scripts", "step*.py"))):
        name = os.path.relpath(py, run_dir)
        with open(py, encoding="utf-8", errors="replace") as f:
            code = f.read()
        out_path = py[:-3] + "_output.txt"
        out = ""
        if os.path.exists(out_path):
            with open(out_path, encoding="utf-8", errors="replace") as f:
                out = f.read()
        parts.append(f"=== {name} ===\n```python\n{cut(code, max_code)}\n```\n"
                     f"--- output ---\n{cut(out, max_out)}\n")
    parts.append("VERDICT TO CHECK:\n" + json.dumps(verdict, indent=2, ensure_ascii=False))
    return "\n".join(parts)


def review(coder, hyp, verdict, run_dir, prompt_path, log, notes=""):
    """One reviewer call (same Qwen server, different instructions, no tools)."""
    from step2_one_hypothesis import extract_json
    with open(prompt_path, encoding="utf-8") as f:
        system = f.read()
    if notes.strip():
        system += "\nTask-specific checks:\n" + notes.strip() + "\n"
    material = review_material(hyp, verdict, run_dir)
    print("[reviewer] checking the verdict ...", end=" ", flush=True)
    r = coder.chat(system, material, max_tokens=16384)
    rev = extract_json(r["answer"]) or {"status": "BAD_REVIEW", "raw": r["answer"][:2000]}
    issues = rev.get("issues") or []
    print(f"{rev.get('status')}, {len(issues)} issue(s), {r['completion_tokens']} tokens, "
          f"{r['seconds']} s")
    log(f"## Review ({r['completion_tokens']} tokens, {r['seconds']} s)\n\n"
        f"**Status:** {rev.get('status')}\n")
    for i in issues:
        log(f"- [{i.get('severity', '?')}] **{i.get('claim', '')}**: {i.get('problem', '')} "
            f"_(evidence: {i.get('evidence', '')})_")
        print(f"   - [{i.get('severity', '?')}] {i.get('problem', '')[:160]}")
    log("")
    return rev, {"completion_tokens": r["completion_tokens"], "seconds": r["seconds"],
                 "prompt_tokens": r["prompt_tokens"]}


def correction_message(rev):
    lines = [f"- [{i.get('severity', '?')}] {i.get('claim', '')}: {i.get('problem', '')} "
             f"(evidence: {i.get('evidence', '')})" for i in rev.get("issues", [])]
    return ("A reviewer checked your verdict against your scripts and outputs and found:\n"
            + "\n".join(lines) +
            "\n\nFix every issue you agree with. Use run_python if a number needs checking. "
            "If you disagree with an issue, show the output that proves it and say so in the "
            "evidence. Then call submit_verdict again with the corrected text.")


# Dry run: a scripted fake coder, to test the loop without any server ----------------
class FakeCoder:
    model = "dry-run"

    def __init__(self):
        self.turn = 0

    def chat(self, system, user, max_tokens=0):
        answer = json.dumps({"status": "OK", "verdict_ok": True, "issues": []})
        return {"answer": answer, "thinking": "", "finish_reason": "stop", "prompt_tokens": 0,
                "completion_tokens": 0, "seconds": 0.0, "tokens_per_s": 0}

    def chat_tools(self, messages, tools):
        self.turn += 1
        script = {
            1: ("run_python", {"purpose": "baseline", "code":
                "from som_lab import load_iris, train_som, evaluate\n"
                "X, Xz, y = load_iris()\nW, _ = train_som(Xz)\nprint(evaluate(Xz, W, y, 8, 5))\n"}),
            2: ("run_python", {"purpose": "this one has a bug on purpose", "code":
                "from som_lab import load_iris\nX, Xz, y = load_iris()\nprint(Xz.shapee)\n"}),
            3: ("run_python", {"purpose": "30k vs 10k steps, 5 seeds", "code":
                "from som_lab import load_iris, train_som, evaluate\nX, Xz, y = load_iris()\n"
                "lower = 0\nfor s in range(5):\n"
                "    q1 = evaluate(Xz, train_som(Xz, seed=s)[0], y, 8, 5)['qe']\n"
                "    q3 = evaluate(Xz, train_som(Xz, steps=30000, seed=s)[0], y, 8, 5)['qe']\n"
                "    lower += q3 < q1\n    print(s, round(q1, 4), round(q3, 4))\n"
                "print('lower in', lower, 'of 5')\n"}),
            4: ("submit_verdict", {"verdict": "SUPPORTED",
                                   "evidence": "dry run: see step03 output",
                                   "numbers": {}}),
        }[min(self.turn, 4)]
        name, args = script
        call = {"id": f"fake_{self.turn}", "name": name, "arguments_text": json.dumps(args)}
        return {"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": call["id"], "type": "function",
                     "function": {"name": name, "arguments": call["arguments_text"]}}]},
                "tool_calls": [call], "answer": "", "thinking": "",
                "finish_reason": "tool_calls", "prompt_tokens": 0,
                "completion_tokens": 0, "seconds": 0.0, "tokens_per_s": 0}


def code_version():
    """What a result depends on: git commit of this code, uncommitted changes, and the clock limit
    of the processor (run times change with it; left out where it is unknown)."""
    limit = machine.limit_ghz()
    clock = {"clock_limit_ghz": limit} if limit else {}
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."],
                               cwd=HERE, capture_output=True, text=True, timeout=10).stdout.strip()
        return {"commit": commit or None, "uncommitted_changes": bool(dirty), **clock}
    except (OSError, subprocess.TimeoutExpired):
        return {"commit": None, **clock}


# Main -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="som_iris",
                    help=f"which problem: {', '.join(list_tasks())}")
    ap.add_argument("--role", default="curious data scientist")
    ap.add_argument("--hypothesis", default=None,
                    help="test this hypothesis directly (skips the researcher)")
    ap.add_argument("--prediction", default="", help="with --hypothesis: its prediction")
    ap.add_argument("--dry-run", action="store_true", help="no LLMs: scripted fake coder")
    ap.add_argument("--max-steps", type=int, default=12, help="tool calls allowed")
    ap.add_argument("--timeout", type=int, default=60, help="seconds per script")
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--rag", default=None, help="index folder (enables search_library)")
    ap.add_argument("--library", action="store_true",
                    help='search_library over the big ZIMs in config "library" (keyword + reranker)')
    ap.add_argument("--rag-k", type=int, default=4)
    ap.add_argument("--fresh", action="store_true",
                    help="do not show the researcher earlier hypotheses")
    ap.add_argument("--coder-prompt", default=DEFAULT_PROMPT,
                    help="system prompt file for the coder, or 'builtin' for the short one")
    ap.add_argument("--sandbox", choices=["auto", "bwrap", "none"], default="auto",
                    help="bwrap = bubblewrap sandbox (Linux); auto = bwrap if available")
    ap.add_argument("--max-memory-gb", type=float, default=3, help="memory cap per script")
    ap.add_argument("--script-threads", type=int, default=2,
                    help="threads train_many may use in the agent's scripts (one map takes a few ms, "
                         "so 2 are plenty; check evals/bench_server.py --cpu-load before raising it)")
    ap.add_argument("--max-context", type=int, default=60000,
                    help="token budget per run (prompt + answer); 0 = no limit. With 4 runs at "
                         "once on a 262K pool, keep it at 60K or below")
    ap.add_argument("--no-findings", action="store_true",
                    help="hide the task's findings.md from the coder (evals: it holds answers)")
    ap.add_argument("--no-review", action="store_true",
                    help="skip the reviewer step")
    ap.add_argument("--review-prompt", default=REVIEW_PROMPT)
    ap.add_argument("--fix-minor", action="store_true",
                    help="also run the correction round for minor issues only")
    ap.add_argument("--fix-steps", type=int, default=4,
                    help="tool calls allowed in the correction round")
    ap.add_argument("--vision", action="store_true",
                    help="let the coder make plots and look at them (Qwen needs --mmproj)")
    args = ap.parse_args()

    if args.dry_run:
        args.task = "som_iris"                 # the scripted fake coder is written for it
    task = load_task(args.task)
    system, prompt_name, prompt_sha = load_system_prompt(args.coder_prompt, args.timeout,
                                                         args.max_steps, task)
    if args.vision:
        system += VISION_ADDON
        if task.vision_notes.strip():
            system += f"Plot notes ({task.title}):\n{task.vision_notes.strip()}\n"
        prompt_name += "+vision"
    if args.dry_run:
        sandbox_mode, sandbox_note = "none", "dry run"
        if args.sandbox != "none":
            import sandbox as _sb
            sandbox_mode, sandbox_note = _sb.resolve_mode(args.sandbox)
    else:
        import sandbox as _sb
        sandbox_mode, sandbox_note = _sb.resolve_mode(args.sandbox)
    print(f"[sandbox] {sandbox_note}")
    record = {"step": 5, "task": task.name, "code_version": code_version(), "sandbox": sandbox_mode, "vision": args.vision,
              "coder_prompt": prompt_name, "coder_prompt_sha": prompt_sha, "role": args.role, "dry_run": args.dry_run, "rag_index": args.rag or ("library" if args.library else None),
              "max_steps": args.max_steps, "findings_shown": bool(task.findings.strip()) and not args.no_findings,
              "started": dt.datetime.now().isoformat(timespec="seconds")}
    t0 = time.time()

    rag = None
    if args.rag and args.library:
        raise SystemExit("Use either --rag (small index) or --library (big ZIMs), not both.")
    if args.rag:
        from llm import load_config
        from rag.index import Index, embedder_from_config
        rag = (Index(args.rag), embedder_from_config(load_config()))
        print(f"[rag] {len(rag[0].chunks)} chunks loaded from {args.rag}")
    elif args.library:
        from llm import load_config
        from rag.zim_search import library_from_config
        rag = library_from_config(load_config())
        for pth, why in rag.skipped:
            print(f"[library] skipped {pth}: {why}")
        print(f"[library] {len(rag.sources)} ZIMs, reranker "
              f"{'on' if rag.reranker else 'off'}: " + ", ".join(n for n, _ in rag.sources))

    # 1. Hypothesis
    if args.dry_run:
        hyp = {"hypothesis": "Training 3x longer lowers QE.",
               "prediction": "30,000 steps give lower QE than 10,000 for at least 4 of 5 seeds."}
        coder = FakeCoder()
        record["researcher"] = {"model": "dry-run"}
    else:
        from llm import load_config, build_models
        researcher, coder = build_models(load_config())
        if args.hypothesis:
            hyp = {"hypothesis": args.hypothesis, "prediction": args.prediction}
            record["researcher"] = {"model": "given on the command line"}
        else:
            hyp = propose_hypothesis(researcher, args.role, record, args.runs_dir,
                                     rag=rag, rag_k=args.rag_k, fresh=args.fresh, task=task)
    record["hypothesis"] = hyp
    if not hyp:
        print("No hypothesis, stopping.")
        return

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.runs_dir, f"{run_id}_agent_{slugify(hyp['hypothesis'])}")
    os.makedirs(run_dir, exist_ok=True)
    for f in task.files:
        shutil.copy(f, run_dir)
    print(f"[task] {task.name}: {task.title}")
    print(f"[coder] prompt: {prompt_name} ({prompt_sha})")
    print(f"\nHYPOTHESIS: {hyp['hypothesis']}\nPREDICTION: {hyp.get('prediction', '')}\n")

    transcript = open(os.path.join(run_dir, "transcript.md"), "w", encoding="utf-8")
    transcript.write(f"# Agent run {run_id}\n\nRole: {args.role}. Coder: {coder.model}. "
                     f"Prompt: {prompt_name} ({prompt_sha}). Step limit: {args.max_steps}.\n\n")

    def log(text):
        transcript.write(text + "\n")
        transcript.flush()

    # 2. Agent loop
    box = Toolbox(run_dir, args.timeout, rag=rag, rag_k=args.rag_k,
                  sandbox_mode=sandbox_mode, max_gb=args.max_memory_gb, vision=args.vision,
                  threads=args.script_threads)
    verdict, steps, messages = agent_loop(coder, hyp, box, args.max_steps, system, log,
                                          intro=task_intro(task, not args.no_findings),
                                          max_context=args.max_context)
    first_verdict, rev, rev_cost, rev2, rev2_cost = verdict, None, None, None, None

    # 3. Reviewer, and one correction round if it found problems
    if verdict:
        if not args.no_review:
            rev, rev_cost = review(coder, hyp, verdict, run_dir, args.review_prompt, log,
                                      task.review_notes)
        rev = add_code_check(rev, verdict, log)
    if verdict and rev:
        majors = [i for i in rev.get("issues") or [] if i.get("severity") == "major"]
        if rev.get("status") == "CORRECTIONS" and (majors or args.fix_minor):
            log("## Correction round\n")
            messages.append({"role": "user", "content": correction_message(rev)})
            print("[agent] correction round ...")
            v2, steps2, messages = agent_loop(coder, hyp, box, args.fix_steps, system, log,
                                              messages=messages, first_turn=len(steps) + 1,
                                              max_context=args.max_context)
            steps += steps2
            if v2:
                verdict = v2
                if not args.no_review:
                    rev2, rev2_cost = review(coder, hyp, verdict, run_dir, args.review_prompt, log,
                                            task.review_notes)
                rev2 = add_code_check(rev2, verdict, log)

    # 3. Save
    tools_used = [t["tool"] for s in steps for t in s["tools"]]
    scripts = [t for s in steps for t in s["tools"]
               if t["tool"] == "run_python" and "script" in t.get("info", {})]
    record.update({
        "coder": {"model": coder.model,
                  "server": coder.server_info() if hasattr(coder, "server_info") else None},
        "steps": steps,
        "result": verdict,
        "first_verdict": first_verdict if first_verdict is not verdict else None,
        "review": rev, "review_cost": rev_cost,
        "review_after_fix": rev2, "review_after_fix_cost": rev2_cost,
        "summary": {
            "turns": len(steps),
            "tool_calls": len([t for t in tools_used if t != "submit_verdict"]),
            "scripts_run": len(scripts),
            "scripts_failed": sum(1 for t in scripts if t["info"].get("exit_code") != 0),
            "scripts_timed_out": sum(1 for t in scripts if t["info"].get("exit_code") is None),
            "script_seconds": round(sum(t["info"].get("seconds") or 0 for t in scripts), 1),
            "searches": tools_used.count("search_library"),
            "files_read": tools_used.count("read_file"),
            "images_viewed": tools_used.count("view_image"),
            "review_status": (rev or {}).get("status", "skipped"),
            "review_issues": len((rev or {}).get("issues") or []),
            "review_major": sum(1 for i in (rev or {}).get("issues") or []
                                if i.get("severity") == "major"),
            "corrected": first_verdict is not verdict,
            "review_after_fix_status": (rev2 or {}).get("status"),
            "coder_tokens": sum(s["completion_tokens"] for s in steps),
            "reviewer_tokens": sum(c["completion_tokens"] for c in (rev_cost, rev2_cost) if c),
            "last_prompt_tokens": steps[-1]["prompt_tokens"] if steps else 0,
            "max_context_used": max((s["prompt_tokens"] + s["completion_tokens"] for s in steps),
                                    default=0),
            "hit_context_budget": any("Context budget reached" in str(m.get("content"))
                                      for m in messages if m.get("role") == "user"),
            "seconds_total": round(time.time() - t0, 1),
        },
        "finished": dt.datetime.now().isoformat(timespec="seconds"),
    })
    with open(os.path.join(run_dir, "record.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    def no_images(m):
        if isinstance(m.get("content"), list):
            m = dict(m, content=[p if p.get("type") != "image_url"
                                 else {"type": "image_url", "image_url": "<image removed>"}
                                 for p in m["content"]])
        return m
    with open(os.path.join(run_dir, "messages.json"), "w", encoding="utf-8") as f:
        json.dump([no_images(m) for m in messages], f, indent=2, ensure_ascii=False)
    log(f"## Summary\n\n```\n{json.dumps(record['summary'], indent=2)}\n```\n")
    transcript.close()

    s = record["summary"]
    print("=" * 60)
    print(f"VERDICT: {(verdict or {}).get('verdict', 'NO VERDICT')}")
    if verdict:
        print(f"EVIDENCE: {verdict.get('evidence', '')}")
        if verdict.get("reading"):
            print(f"READING: {verdict['reading']}")
        if verdict.get("not_tested"):
            print(f"NOT TESTED: {verdict['not_tested']}")
        for part in verdict.get("parts") or []:
            if isinstance(part, dict):
                print(f"  [{part.get('holds', '?'):6s}] {part.get('part', '')}")
        if verdict.get("figure_notes"):
            print(f"FIGURES: {verdict['figure_notes']}")
    print(f"REVIEW: {s['review_status']} ({s['review_issues']} issues, {s['review_major']} major)"
          + (f" -> corrected, re-review: {s['review_after_fix_status']}" if s["corrected"] else ""))
    print(f"{s['turns']} turns, {s['scripts_run']} scripts ({s['scripts_failed']} failed), "
          f"{s['searches']} searches, {s['coder_tokens']} coder + {s['reviewer_tokens']} reviewer tokens, "
          f"{s['seconds_total']} s")
    print(f"Saved in: {run_dir}  (read transcript.md)")


if __name__ == "__main__":
    main()
