"""The builder: a model writes a program, runs it, looks at its pictures and repairs it until it does what the task says.

The first part of the new pipeline, and what evals/code_exam.py tests. The older agents (step 5, step 10) hand in one Python script per
call. This one gets a folder, writes files into it and runs commands, so it works in every language that is installed.

    shop = Workshop(folder, mode)                        # mode: sandbox.resolve_mode("auto", hide=...)
    record = build(model, system, task, shop, "transcript.md")

The commands run in the sandbox (sandbox.py): no network, no home folder, writing only in the own folder, limits for time and memory.
"""
import base64
import json
import os
import struct
import sys
import time

import sandbox
from llm import whole_arguments
from step5_agent import cut

HERE = os.path.dirname(os.path.abspath(__file__))
LLM_TOOLS = os.path.join(os.path.dirname(HERE), "tools")      # check_figure for the pictures
MAX_OUTPUT = 4000                                              # characters of one command that go back to the model
MAX_PIXELS = 1200


def _tool(name, text, /, **props):
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [
    _tool("write_file", "Write a text file into your folder. An older file with this name is replaced.", name="file name, for example som.py", text="the complete content"),
    _tool("edit_file", "Replace one passage of a file. Shorter than writing the whole file again.", name="file name",
          old="the passage exactly as it is in the file, long enough to be found only once", new="the text that takes its place"),
    _tool("run", "Run a bash command in your folder, for example: python3 som.py. Returns the exit code, the time, the largest memory and the output (long output is cut in the "
          "middle).", command="the command"),
    _tool("view_image", f"Look at a PNG or JPG file in your folder, at most {MAX_PIXELS} pixels wide and high. You see it in the next message.", name="file name"),
    _tool("finish", "End the work. Call it when all files are there and checked.", summary="2 to 4 sentences: what you checked and how, and what you did not check"),
]
SEARCH = _tool("search_library", "Search offline copies of Wikipedia, Stack Overflow and the manuals of the languages. Returns a few short passages.",
               query="a few key words in English, for example: python csv skip header line")


def picture_size(data):
    """(width, height) of a PNG, or None."""
    return struct.unpack(">II", data[16:24]) if data[:8] == b"\x89PNG\r\n\x1a\n" else None


class Workshop:
    """The folder of one task and the tools that work in it."""

    def __init__(self, folder, mode, timeout=300, ram_gb=2, threads=4, eyes=True, finish=TOOLS[-1], library=None, look_first=0):
        """library: a function that answers (text, what was found) to a query, see reader() in rag/zim_search.py. Without it there is no search_library.
        look_first: so many searches have to come before the first write_file."""
        self.folder, self.mode, self.timeout, self.ram_gb, self.threads, self.eyes, self.finish = os.path.realpath(folder), mode, timeout, ram_gb, threads, eyes, finish
        self.images, self.count, self.library = [], {"runs": 0, "failed_runs": 0, "looks": 0, "script_seconds": 0.0}, library
        self.look_first = look_first if library else 0
        if library:
            self.count["searches"] = []

    def tools(self):
        return [t for t in TOOLS[:-1] if self.eyes or t["function"]["name"] != "view_image"] + ([SEARCH] if self.library else []) + [self.finish]

    def path(self, name):
        """The place of a file, or None if it is outside the folder (also over a link that a program has made)."""
        p = os.path.realpath(os.path.join(self.folder, str(name)))
        return p if p.startswith(self.folder + os.sep) else None

    def write_file(self, a):
        p = self.path(a["name"])
        if p is None:
            return "Not allowed: only files in your folder."
        done = len(self.count.get("searches", ()))
        if done < self.look_first:
            return f"Not written yet: first look into the library with search_library, at least {self.look_first} times. So far: {done}. Then send the file again."
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(str(a["text"]))
        return f"{a['name']}: {len(str(a['text']).splitlines())} lines written."

    def edit_file(self, a):
        p = self.path(a["name"])
        if p is None or not os.path.isfile(p):
            return f"There is no file {a['name']}. In your folder: {', '.join(sorted(os.listdir(self.folder)))}"
        with open(p, encoding="utf-8", newline="") as f:
            text = f.read()
        n = text.count(str(a["old"])) if a["old"] else 0
        if n != 1:
            return f"Nothing changed: the old passage is in the file {n} times. It must be there exactly once, with the same spaces and line ends."
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(str(a["old"]), str(a["new"])))
        return f"{a['name']}: changed."

    def command(self, command, niceness=10, timeout=None):
        """(exit code or None, stdout, stderr, {"seconds", "peak_mb"}) of a bash command in the sandbox."""
        n, info = str(self.threads), {}
        env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""), PYTHONPATH=LLM_TOOLS, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n, JULIA_NUM_THREADS=n, MPLBACKEND="Agg")
        rc, out, err = sandbox.run(["bash", "-c", command], self.folder, self.mode, timeout or self.timeout, env=env, max_gb=None, niceness=niceness, ram_gb=self.ram_gb, info=info)
        return rc, out, err, info

    def run(self, a):
        rc, out, err, info = self.command(str(a["command"]))
        self.count["runs"] += 1
        self.count["failed_runs"] += rc != 0
        self.count["script_seconds"] = round(self.count["script_seconds"] + info["seconds"], 2)
        memory = f"   largest memory: {info['peak_mb']:.0f} MB" if info["peak_mb"] >= 1 else ""        # a very short command ends before it is measured
        return (f"exit code: {rc}   time: {info['seconds']} s{memory}\n--- stdout ---\n{cut(out, MAX_OUTPUT)}"
                + (f"\n--- stderr ---\n{cut(err, MAX_OUTPUT // 2)}" if err.strip() else ""))

    def view_image(self, a):
        p = self.path(a["name"])
        if p is None or not os.path.isfile(p) or os.path.splitext(p)[1].lower() not in (".png", ".jpg", ".jpeg"):
            return "There is no such PNG or JPG file in your folder."
        with open(p, "rb") as f:
            data = f.read()
        if len(data) > 1_500_000 or max(picture_size(data) or (0,)) > MAX_PIXELS:
            return f"This picture is too large to look at ({len(data) // 1000} KB, {picture_size(data)}). Save a smaller copy, at most {MAX_PIXELS} pixels wide and high."
        self.images.append((a["name"], f"data:image/{'png' if picture_size(data) else 'jpeg'};base64,{base64.b64encode(data).decode()}"))
        self.count["looks"] += 1
        return "You see it in the next message."

    def search_library(self, a):
        text, found = self.library(str(a["query"]))
        self.count["searches"].append({"query": str(a["query"])[:300], **found})
        return text

    def call(self, name, arguments_text):
        """Answer of one tool, as text. A mistake of the model never ends the work."""
        try:
            a = json.loads(arguments_text or "{}")
            assert isinstance(a, dict)
        except (json.JSONDecodeError, AssertionError) as e:
            return f"Your arguments were not a valid JSON object ({e}). Try again."
        known = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in self.tools()}
        if name not in known or name == "finish":
            return f"There is no tool {name!r}. The tools: {', '.join(known)}."
        for also, right in (("path", "name"), ("file", "name"), ("filename", "name"), ("content", "text"), ("cmd", "command")):       # names that other programs use
            if right in known[name] and right not in a and also in a:
                a[right] = a[also]
        missing = [k for k in known[name] if k not in a]
        if missing:
            return f"Missing: {', '.join(missing)}. {name} needs {', '.join(known[name])}."
        try:
            return getattr(self, name)(a)
        except (OSError, UnicodeError, ValueError) as e:
            return f"That did not work: {type(e).__name__}: {str(e)[:300]}"


def _shown(name, text):
    """One tool call for the transcript."""
    try:
        a = json.loads(text)
    except json.JSONDecodeError:
        return f"## {name}\n\n```\n{cut(text)}\n```"
    a = a if isinstance(a, dict) else {"": a}
    long = [k for k, v in a.items() if "\n" in str(v) or len(str(v)) > 150]
    return f"## {name} " + " ".join(str(v) for k, v in a.items() if k not in long) + "".join(f"\n\n{k}:\n````\n{a[k]}\n````" for k in long)


def build(model, system, task, shop, transcript, max_steps=30, max_context=60000, max_tokens=24576):
    """The model works on one task until it calls finish or reaches a limit. Returns what it has cost.

    A server that is gone raises RuntimeError: then this try does not count. Everything else is a result, also a server that answers but does not
    take the requests of this chat ("server error").
    "summary" is the text of the finish tool, "said" is all that it was called with (a reviewer has its own finish tool)."""
    for k, v in (("max_steps", max_steps), ("timeout", shop.timeout), ("ram_gb", shop.ram_gb)):
        system = system.replace("{" + k + "}", str(v))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    out = {"finished": False, "summary": "", "said": {}, "turns": 0, "steps": 0, "tokens": 0, "model_seconds": 0.0, "context": 0, "cut_off": 0, "end": "finish"}
    start, silent, last = time.time(), 0, False
    with open(transcript, "w", encoding="utf-8", newline="\n") as f:
        def note(text):
            f.write(text + "\n\n")
            f.flush()
        note(f"# The task\n\n{task}\n\n# The work")
        while not out["finished"] and not last:
            if out["steps"] >= max_steps or out["context"] >= max_context:
                last, out["end"] = True, "step limit" if out["steps"] >= max_steps else "context limit"
                messages.append({"role": "user", "content": "You have reached the limit. Call finish now."})
            try:
                r = model.chat_tools(messages, shop.tools(), max_tokens=max_tokens)
            except RuntimeError as e:
                out["end"] = "context limit" if "context" in str(e) else "server error"
                if out["end"] == "server error" and "error" in getattr(model, "server_info", lambda: {"error": "nobody to ask"})():
                    raise                                     # it is gone, for the other chats too
                note(f"The server did not take this request: {str(e)[:500]}")
                break
            messages.append(r["message"])
            out["turns"] += 1
            out["tokens"] += r["completion_tokens"]
            out["model_seconds"] = round(out["model_seconds"] + r["seconds"], 1)
            out["context"] = r["prompt_tokens"] + r["completion_tokens"]
            out["cut_off"] += r["finish_reason"] == "length"
            note(f"_Turn {out['turns']}: {r['completion_tokens']} tokens, {r['seconds']} s, context {out['context']}_" + (f"\n\n{r['answer']}" if r["answer"] else ""))
            if not r["tool_calls"]:
                silent += 1
                if silent > 3:
                    out["end"] = "no tool call"
                    break
                messages.append({"role": "user", "content": "Your answer was cut off, it was too long. Think less and use a tool now." if r["finish_reason"] == "length"
                                 else "Please use a tool. When all files are there and checked, call finish."})
                continue
            for c in r["tool_calls"]:
                out["steps"] += 1
                if c["name"] == "finish":
                    try:
                        out["said"] = dict(json.loads(c["arguments_text"]))
                    except (ValueError, TypeError):
                        out["said"] = {"summary": c["arguments_text"]}
                    out["summary"] = str(out["said"].get("summary", ""))
                    out["finished"], answer = True, "Done."
                else:
                    answer = "The limit is reached. Only finish works now." if last else shop.call(c["name"], c["arguments_text"])
                    if r["finish_reason"] == "length" and whole_arguments(c["arguments_text"]) != c["arguments_text"]:
                        answer = ("Your answer was too long and was cut off in the middle of this call, so nothing was done. Think less. Write a long file in parts: "
                                  "the first part with write_file, the next ones with run and cat >> name << 'EOF'.")
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": answer})
                note(f"{_shown(c['name'], c['arguments_text'])}\n\n```\n{answer}\n```")
            for name, url in shop.images:
                messages.append({"role": "user", "content": [{"type": "text", "text": f"{name}:"}, {"type": "image_url", "image_url": {"url": url}}]})
            shop.images = []
    return {**out, **shop.count, "seconds": round(time.time() - start, 1)}
