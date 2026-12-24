"""A stand-in for llama-server: it loads for a moment and answers with prepared tool calls. For everything that starts a model itself.

  python standin_model.py --alias muse --port 8081 --plays plays.json

plays.json: [{"if": "a word of the task", "turns": [{"tool": "write_file", "args": {"name": "a.py", "text": "..."}, "wait": 0.5}, ...]}, ...]
The first play whose word is in the task is used. {"say": "..."} is an answer without a tool. wait: seconds until this answer comes. <plays>.log gets every request, and "hung up" when the
other side does not wait for the answer.
"""
import argparse
import json
import select
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--alias", default="muse")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--plays", required=True)
ap.add_argument("--loading", type=float, default=0.6)
ap.add_argument("--pace", type=float, default=0.0, help="seconds for each turn")
ap.add_argument("--blind", action="store_true", help="without the picture file")
ap.add_argument("--dies", action="store_true")
a = ap.parse_args()
print(f"stand-in {a.alias} starts", flush=True)
if a.dies:
    sys.exit("error: out of memory on the card")
ready = time.time() + a.loading


def note(text):
    with open(a.plays + ".log", "a", encoding="utf-8") as f:
        f.write(text + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def answer(self, value, code=200):
        data = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if time.time() < ready:
            return self.answer({"error": {"message": "Loading model"}}, 503)
        if self.path == "/v1/models":
            return self.answer({"data": [{"id": a.alias}]})
        return self.answer({"model_path": f"/models/{a.alias}.gguf", "build_info": "stand-in", "total_slots": 1, "modalities": {"vision": not a.blind},
                            "default_generation_settings": {"n_ctx": 32768}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        task = next(m["content"] for m in body["messages"] if m["role"] == "user")
        if not isinstance(task, str):                                           # with a picture
            task = " ".join(x.get("text", "") for x in task)
        note(json.dumps({"alias": a.alias, "system": str(body["messages"][0]["content"]), "task": task, "tools": [t["function"]["name"] for t in body.get("tools", [])],
                         "last": str(body["messages"][-1]["content"])[:3000], "max_tokens": body.get("max_tokens")}))
        with open(a.plays, encoding="utf-8") as f:
            turns = next((p["turns"] for p in json.load(f) if p["if"] in task), [{"tool": "finish", "args": {"summary": "nothing to do"}}])
        n = min(sum(m["role"] == "assistant" for m in body["messages"]), len(turns) - 1)
        end = time.time() + turns[n].get("wait", a.pace)
        while time.time() < end:
            if select.select([self.connection], [], [], 0.05)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                return note("hung up")
        message = {"role": "assistant", "content": turns[n].get("say", "")}
        if "tool" in turns[n]:
            message["tool_calls"] = [{"id": f"c{n}", "type": "function", "function": {"name": turns[n]["tool"], "arguments": json.dumps(turns[n]["args"])}}]
        self.answer({"id": "x", "object": "chat.completion", "created": 0, "model": a.alias, "usage": {"prompt_tokens": 900, "completion_tokens": 420, "total_tokens": 1320},
                     "choices": [{"index": 0, "finish_reason": "stop", "message": message}]})


ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
