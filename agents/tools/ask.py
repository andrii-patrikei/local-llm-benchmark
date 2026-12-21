"""Ask one question to a local llama-server and show speed: a quick health check.

  python tools/ask.py --port 8086 "In two sentences: what is a self-organizing map?"
  python tools/ask.py --host 100.127.4.59 --port 8086 --effort low "..."
  python tools/ask.py --file tasks/som_iris/context.md --file tasks/som_iris/api.md "Propose 3 hypotheses."

Prints the answer, how much the model thought, and llama-server's own timings
(reading = prompt t/s, writing = generation t/s). The key is read like the start
scripts read it: first line of llm_key.txt (D:\\LLMs\\servers or ~/LLMs/servers),
or env LLM_API_KEY.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

KEY_FILES = [r"D:\LLMs\servers\llm_key.txt", os.path.expanduser("~/LLMs/servers/llm_key.txt")]


def read_key():
    if os.environ.get("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"].strip()
    for p in KEY_FILES:
        if os.path.exists(p):
            # utf-8-sig drops a Notepad BOM; keep the rest exactly like "set /p" does
            return open(p, encoding="utf-8-sig").readline().strip().strip('"')
    raise SystemExit("No llm_key.txt found (looked in: " + ", ".join(KEY_FILES) + ")")


def show_template(host, port):
    """Which switches does this model's chat template understand? (e.g. reasoning_effort)"""
    import re
    req = urllib.request.Request(f"http://{host}:{port}/props",
                                 headers={"Authorization": "Bearer " + read_key()})
    with urllib.request.urlopen(req, timeout=60) as r:
        props = json.loads(r.read().decode())
    tpl = props.get("chat_template") or ""
    print(f"chat template: {len(tpl)} characters")
    names = sorted(set(re.findall(r"[A-Za-z_]*(?:reason|think|effort|budget)[A-Za-z_]*", tpl, re.I)))
    print("names in it:", ", ".join(names) or "none")
    for line in tpl.splitlines():
        if re.search(r"reason|think|effort|budget", line, re.I):
            print("   ", line.strip()[:200])


def main():
    ap = argparse.ArgumentParser(description="Ask a local llama-server one question.")
    ap.add_argument("question", nargs="?", default="")
    ap.add_argument("--template", action="store_true",
                    help="show the lines of the server's chat template that mention reasoning/thinking/effort")
    ap.add_argument("--file", action="append", default=[],
                    help="put this text file before the question (repeatable), e.g. a task's context.md")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8086)
    ap.add_argument("--model", default="")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--effort", default="low", help='reasoning_effort sent to the chat template ("" = none)')
    a = ap.parse_args()
    if a.template:
        show_template(a.host, a.port)
        return
    text = "".join(open(f, encoding="utf-8").read().strip() + "\n\n" for f in a.file) + a.question
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": a.max_tokens}
    if a.model:
        body["model"] = a.model
    if a.effort:
        body["chat_template_kwargs"] = {"reasoning_effort": a.effort}
    url = f"http://{a.host}:{a.port}/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + read_key(), "Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Cannot reach {url}: {e.reason}")
    m = data["choices"][0]["message"]
    t = data.get("timings") or {}
    u = data.get("usage") or {}
    print(m.get("content") or "(empty answer)")
    print("-" * 60)
    print(f"thinking chars: {len(m.get('reasoning_content') or '')}   "
          f"finish: {data['choices'][0].get('finish_reason')}")
    print(f"prompt: {u.get('prompt_tokens')} tokens, read {t.get('prompt_per_second', 0):.1f} t/s   "
          f"answer: {u.get('completion_tokens')} tokens, write {t.get('predicted_per_second', 0):.1f} t/s   "
          f"total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
