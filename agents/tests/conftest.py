"""Shared test helpers: a fake OpenAI-compatible server (like llama-server) whose
answers come from a Python function, so the agent can be tested without any model."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

AGENTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AGENTS)


class FakeServer:
    """reply(body, server) -> assistant message dict. Every request body is kept in .requests.
    "_finish" in the message is the reason why it ended ("length": cut off), "_code" an error of the server with its content as the text.
    Like llama-server it refuses a chat with a broken tool call in its history."""

    def __init__(self, reply):
        self.reply = reply
        self.requests = []
        self.state = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj, code=200):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith("/props"):
                    self._send({"model_path": "/models/fake.gguf", "build_info": "test",
                                "default_generation_settings": {"n_ctx": 4096},
                                "total_slots": 1, "modalities": {"vision": False}})
                elif self.path == "/health":
                    self._send({"status": "ok"})
                else:
                    self._send({"error": "not found"}, 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                body["_auth"] = self.headers.get("Authorization")
                outer.requests.append(body)
                for call in (c for m in body["messages"] for c in m.get("tool_calls") or []):
                    try:
                        json.loads(call["function"]["arguments"])
                    except ValueError as e:
                        return self._send({"error": {"code": 500, "message": f"Failed to parse tool call arguments as JSON: {e}", "type": "server_error"}}, 500)
                msg = dict(outer.reply(body, outer))
                finish, code = msg.pop("_finish", "stop"), msg.pop("_code", 200)
                if code != 200:
                    return self._send({"error": {"code": code, "message": msg["content"], "type": "server_error"}}, code)
                self._send({"id": "x", "object": "chat.completion", "created": 0,
                            "model": body.get("model", "fake"),
                            "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 7,
                                      "total_tokens": 18}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()


def tool_call(name, args, i=1, content=""):
    return {"role": "assistant", "content": content, "tool_calls": [
        {"id": f"call_{i}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.fixture
def fake_server():
    """Usage: with fake_server(reply_fn) as srv: ... srv.url, srv.requests"""
    return FakeServer


@pytest.fixture
def run_dir(tmp_path):
    """A run folder like the agent makes: som_lab.py and iris.csv copied in."""
    import shutil
    d = tmp_path / "run"
    d.mkdir()
    shutil.copy(os.path.join(AGENTS, "som_lab.py"), d)
    shutil.copy(os.path.join(AGENTS, "data", "iris.csv"), d)
    return str(d)


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    """Write a config.json pointing at a given URL and make load_config() use it."""
    def make(url):
        key = tmp_path / "key.txt"
        key.write_text('"test-key"\n')                # quotes on purpose: must be stripped
        cfg = {"researcher": {"url": url, "model": "gemma"},
               "coder": {"url": url, "model": "qwen"}, "api_key_file": str(key)}
        path = tmp_path / "config.json"
        path.write_text(json.dumps(cfg))
        monkeypatch.setenv("AGENTS_CONFIG", str(path))
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        return str(path)
    return make
