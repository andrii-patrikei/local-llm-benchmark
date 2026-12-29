"""everyday/server.py: the laptop answers word by word, a hard job goes to the program of the PC and comes back, and nobody else gets an answer.
The PC is the real phone/server.py with a stand-in for Muse. The small model is a stand-in too."""
import base64
import http.client
import importlib.util
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import AGENTS
from test_phone import lab, pytestmark  # noqa: F401  (the PC)

spec = importlib.util.spec_from_file_location("everyday_server", os.path.join(AGENTS, "everyday", "server.py"))
everyday = importlib.util.module_from_spec(spec)
spec.loader.exec_module(everyday)
JPG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xe0 a photo").decode()


class Small(BaseHTTPRequestHandler):
    """A small model: it repeats the last text word by word. "slowly" takes long, "breaks" ends in the middle, "blind" is the error for a picture."""
    seen, gone, loading = [], threading.Event(), False

    def log_message(self, *a):
        pass

    def give(self, value, code=200):
        data = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.give({"data": [{"id": "everyday"}]}, 503 if Small.loading else 200)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers["Authorization"] != "Bearer the-key":
            return self.give({"error": "key"}, 401)
        Small.seen.append(body)
        last = body["messages"][-1]["content"]
        text = last if isinstance(last, str) else last[-1]["text"]
        if "blind" in text:
            return self.give({"error": {"message": "image input is not supported - hint: you may need to provide the mmproj"}}, 500)
        self.send_response(200)
        self.end_headers()

        def piece(delta, finish=None, **more):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}], **more}).encode() + b"\n\n")
            self.wfile.flush()
        try:
            if body["chat_template_kwargs"]["enable_thinking"]:
                piece({"reasoning_content": "hmm"})
            for w in text.split()[:30] * (200 if "slowly" in text else 1):
                piece({"content": w + " "})
                time.sleep(0.05 if "slowly" in text else 0)
            if "breaks" not in text:
                piece({}, "stop")
                self.wfile.write(b'data: {"choices": [], "usage": {"completion_tokens": 7}}\n\ndata: [DONE]\n\n')
        except OSError:
            Small.gone.set()


@pytest.fixture
def small():
    Small.seen, Small.gone, Small.loading = [], threading.Event(), False
    s = ThreadingHTTPServer(("127.0.0.1", 0), Small)
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


class Laptop:
    def __init__(self, folder, model, pc="http://127.0.0.1:9", key="the-key"):
        self.desk = everyday.Desk(str(folder), model, key, pc)
        self.web = everyday.serve(self.desk, 0, ("laptop.tail1.ts.net", "me@example.com"))

    def raw(self, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.web.server_address[1], timeout=20)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"X-Phone": "1", **{k.replace("_", "-"): v for k, v in headers.items()}})
        r = c.getresponse()
        return r.status, r.headers, r.read()

    def ask(self, path, body=None):
        status, _, data = self.raw(path, body)
        return {"status": status, **json.loads(data)}

    def say(self, text, chat="new", **more):
        a = self.ask(f"/api/chats/{chat}/say", {"text": text, **more})
        return a["id"] if a["status"] == 200 else a

    def wait(self, chat, states=("done", "failed", "stopped"), seconds=40):
        end = time.time() + seconds
        while (m := self.ask(f"/api/chats/{chat}")["messages"][-1]).get("state") not in states:
            assert time.time() < end, m
            time.sleep(0.05)
        return m


@pytest.fixture
def laptop(tmp_path, small):
    one = Laptop(tmp_path / "chats", small)
    yield one
    one.web.shutdown()


def find_pc(one):
    end = time.time() + 10
    while not (pc := one.ask("/api/state")["pc"]):
        assert time.time() < end
        time.sleep(0.05)
    return pc


# the small model -------------------------------------------------------------------------------
def test_an_answer_and_the_next_question(laptop):
    name = laptop.say("Good morning\nmy friend")
    m = laptop.wait(name)
    assert (m["state"], m["text"]) == ("done", "Good morning my friend") and m["speed"] > 0
    laptop.wait(laptop.say("And now", name, think=True))
    first, second = Small.seen
    assert not first["chat_template_kwargs"]["enable_thinking"] and second["chat_template_kwargs"]["enable_thinking"]
    assert [x["content"] for x in second["messages"][1:]] == ["Good morning\nmy friend", "Good morning my friend", "And now"]
    s = laptop.ask("/api/state")
    assert s["model"] == "everyday" and s["pc"] is None and [c["title"] for c in s["chats"]] == ["Good morning"]


def test_stop_ends_the_model_and_keeps_the_words(laptop):
    name = laptop.say("slowly please")
    end = time.time() + 10
    while not laptop.ask(f"/api/chats/{name}")["messages"][-1]["text"]:
        assert time.time() < end
        time.sleep(0.05)
    assert "not finished" in laptop.say("me too", name)["error"]
    laptop.ask(f"/api/chats/{name}/stop", {})
    m = laptop.wait(name)
    assert m["state"] == "stopped" and m["text"].startswith("slowly") and Small.gone.wait(5)
    assert laptop.wait(laptop.say("again", name))["text"] == "again"


def test_a_photo(laptop):
    name = laptop.say("What is it", picture=JPG)
    laptop.wait(name)
    assert Small.seen[0]["messages"][1]["content"][0]["image_url"]["url"] == JPG
    photo = laptop.ask(f"/api/chats/{name}")["messages"][0]["picture"]
    status, headers, data = laptop.raw(f"/photo/{photo}")
    assert (status, headers["Content-Type"], data[:2]) == (200, "image/jpeg", b"\xff\xd8")
    assert laptop.raw(f"/photo/{name}.json")[0] == 404 and laptop.raw("/photo/..%2Fx")[0] == 404
    for bad in ("data:text/html;base64,PGI+", "data:image/jpeg;base64,PGI+", "x", 5):
        assert laptop.say("x", picture=bad)["status"] == 400
    assert "cannot look at pictures" in laptop.wait(laptop.say("blind", picture=JPG))["note"]


def test_troubles_are_explained(laptop, tmp_path, small):
    m = laptop.wait(laptop.say("it breaks here"))
    assert m["state"] == "failed" and "in the middle" in m["note"] and m["text"] == "it breaks here"
    assert laptop.say(" ")["status"] == 400 and laptop.say("x" * 60001)["status"] == 400 and laptop.ask("/api/chats/nothing/say", {"text": "x"})["status"] == 400
    for model, key, words in (("http://127.0.0.1:9", "the-key", "does not answer"), (small, "wrong", "key")):
        other = everyday.Desk(str(tmp_path / words[:3]), model, key)
        name = other.say("new", {"text": "hello"})
        end = time.time() + 10
        while (m := other.one(name)["messages"][-1])["state"] == "writing":
            assert time.time() < end
            time.sleep(0.05)
        assert m["state"] == "failed" and words in m["note"]


def test_a_long_chat_loses_its_beginning(laptop):
    name = laptop.say("old " * 9000)
    laptop.wait(name)
    laptop.wait(laptop.say("middle " * 5000, name))
    m = laptop.wait(laptop.say("the last one", name))
    assert m["left_out"] and Small.seen[-1]["messages"][-1]["content"] == "the last one" and "old old" not in json.dumps(Small.seen[-1]["messages"][1:2])


def test_chats_survive_a_restart_and_can_be_deleted(laptop, tmp_path, small):
    name = laptop.say("Добрий день", picture=JPG)
    laptop.wait(name)
    path = tmp_path / "chats" / f"{name}.json"
    chat = json.loads(path.read_text(encoding="utf-8"))
    chat["messages"][-1]["state"] = "writing"                                  # the laptop went off in the middle
    path.write_text(json.dumps(chat), encoding="utf-8")
    again = everyday.Desk(str(tmp_path / "chats"), small, "the-key")
    assert again.one(name)["messages"][0]["text"] == "Добрий день" and again.one(name)["messages"][-1]["state"] == "stopped"
    laptop.ask(f"/api/chats/{name}/delete", {})
    assert not os.listdir(tmp_path / "chats") and laptop.raw(f"/api/chats/{name}")[0] == 404


# Muse on the PC --------------------------------------------------------------------------------
def test_a_hard_job_goes_to_the_pc_and_comes_back(lab, tmp_path, small):  # noqa: F811
    one = Laptop(tmp_path / "chats", small, f"http://127.0.0.1:{lab.web.server_address[1]}")
    assert find_pc(one)["busy"] == 0
    name = one.say("I like blue")
    one.wait(name)
    assert one.ask(f"/api/chats/{name}/give", {"text": "a good one"})["id"] == name
    assert "still works" in one.ask(f"/api/chats/{name}/give", {"text": "more"})["error"]
    m = one.wait(name)
    assert m["state"] == "done" and m["summary"] == "The answer is 42." and m["out"] == "drew 42" and m["pictures"] == ["again/map.png"] and m["url"].endswith(m["job"])
    task = lab.requests()[0]["task"]
    assert task.startswith("a good one") and "Person: I like blue" in task                                    # Muse knows what was said before
    status, headers, data = one.raw(f"/pc/{m['job']}/again/map.png")
    assert (status, headers["Content-Type"], data[:4]) == (200, "image/png", b"\x89PNG") and "sandbox" in headers["Content-Security-Policy"]
    for other in ("again/draw.py", "job.json", "../../x", "again/../../x.png"):
        assert one.raw(f"/pc/{m['job']}/{other}")[0] == 404
    one.wait(one.say("What came out", name))
    assert "The answer is 42." in Small.seen[-1]["messages"][-2]["content"]                                   # the small model knows the result
    one.ask(f"/api/chats/{name}/give", {"text": "warmer colours"})
    second = one.wait(name)
    assert second["state"] == "done" and lab.ask(f"/api/jobs/{second['job']}")["parent"] == m["job"]          # it goes on with the same program
    one.web.shutdown()


def test_stop_a_job_and_a_pc_that_goes_off(lab, tmp_path, small):  # noqa: F811
    one = Laptop(tmp_path / "chats", small, f"http://127.0.0.1:{lab.web.server_address[1]}")
    find_pc(one)
    name = one.ask("/api/chats/new/give", {"text": "a long thought"})["id"]
    one.wait(name, ("working",))
    one.ask(f"/api/chats/{name}/stop", {})
    assert one.wait(name)["state"] == "stopped"
    name = one.ask("/api/chats/new/give", {"text": "a long thought"})["id"]
    one.wait(name, ("working",))
    one.desk.pc.url = "http://127.0.0.1:9"
    end = time.time() + 10
    while "does not answer" not in (m := one.ask(f"/api/chats/{name}")["messages"][-1]).get("note", ""):
        assert time.time() < end
        time.sleep(0.1)
    assert m["state"] == "working"                                                                            # not lost, it is asked again later
    one.web.shutdown()


def test_without_the_pc_the_laptop_works(laptop):
    a = laptop.ask("/api/chats/new/give", {"text": "a good one"})
    assert a["status"] == 400 and "PC does not answer" in a["error"] and not laptop.desk.chats
    assert laptop.wait(laptop.say("hello"))["state"] == "done"


def test_the_pc_is_found_by_itself(lab, monkeypatch):  # noqa: F811
    peers = {"a": {"DNSName": "phone.t.ts.net.", "Online": True, "OS": "android"}, "b": {"DNSName": "off.t.ts.net.", "Online": False, "OS": "linux"},
             "c": {"DNSName": "other.t.ts.net.", "Online": True, "OS": "linux"}, "d": {"DNSName": "pc.t.ts.net.", "Online": True, "OS": "linux"}}
    asked = []

    def fetch(url, *a, **b):
        asked.append(url)
        if "pc.t" not in url:
            raise everyday.Trouble("no")
        return "", json.dumps(lab.ask("/api/state")).encode()
    monkeypatch.setattr(everyday, "tailscale", lambda: {"Peer": peers})
    monkeypatch.setattr(everyday, "fetch", fetch)
    pc = everyday.PC()
    assert pc._look()["url"] == "https://pc.t.ts.net" and asked == ["https://other.t.ts.net/api/state", "https://pc.t.ts.net/api/state"]


# who gets an answer ----------------------------------------------------------------------------
def test_only_the_owner_gets_an_answer(laptop):
    me = {"Host": "laptop.tail1.ts.net", "Tailscale_User_Login": "me@example.com", "X_Forwarded_For": "100.99.1.2"}
    assert laptop.raw("/api/state", **me)[0] == 200 and laptop.raw("/")[0] == 200 and laptop.web.server_address[0] == "127.0.0.1"
    for wrong in ({"Host": "evil.example"}, {**me, "Tailscale_User_Login": "guest@example.com"}, {**me, "Host": "evil.example"}, {"X_Forwarded_For": "8.8.8.8"}):
        assert laptop.raw("/api/state", **wrong)[0] == 403 and laptop.raw("/", **wrong)[0] == 403
        assert laptop.raw("/api/chats/new/say", {"text": "x"}, **wrong)[0] == 403
    assert laptop.raw("/api/chats/new/say", {"text": "x"}, X_Phone="0")[0] == 403 and not laptop.desk.chats


# online and notes ------------------------------------------------------------------------------
import online  # noqa: E402  (everyday/server.py has put its folder on the path)

WEB = {"results": [{"title": "Page one", "url": "https://a.example/x", "content": "The bridge is 137 m high."}, {"title": "Bad", "url": "javascript:alert(1)", "content": "x"}]}
WIKI = {"query": {"pages": [{"title": "Second", "index": 2, "fullurl": "https://en.wikipedia.org/wiki/B", "extract": "b"}, {"title": "First", "index": 1, "fullurl": "https://en.wikipedia.org/wiki/A", "extract": "a"}]}}


@pytest.fixture
def net(monkeypatch, laptop, tmp_path):
    """The internet: asked keeps what leaves the laptop. fails: an error for the web search or for all."""
    class Net:
        asked, fails, key = [], {}, tmp_path / "tavily_key.txt"

        def fetch(self, url, body=None, key=None):
            where = "web" if url == online.WEB else "wiki"
            self.asked.append((where, body and body["query"] or url, key))
            if where in self.fails:
                raise self.fails[where]
            return WEB if where == "web" else WIKI
    n = Net()
    n.asked, n.fails = [], {}
    n.key.write_text("tvly-test\n")
    laptop.desk.online.key_file = str(n.key)
    monkeypatch.setattr(online, "fetch", n.fetch)
    old = Small.do_POST

    def post(self):                                                            # the request for the search words is not a stream
        size = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.peek(size)[:size])
        if body.get("stream"):
            return old(self)
        self.rfile.read(size)
        Small.seen.append(body)
        text = body["messages"][-1]["content"]
        self.give({"choices": [{"message": {"content": "NONE" if "thanks" in text else "bridge height me@x.ca 250-555-01-99"}}]})
    monkeypatch.setattr(Small, "do_POST", post)
    return n


def test_check_online(laptop, net):
    laptop.ask("/api/notes", {"text": "I live in Vernon"})
    name = laptop.say("How high is it", online=True)
    m = laptop.wait(name)
    assert net.asked == [("web", "bridge height", "tvly-test")]                                               # no mail address, no phone number
    assert m["search"]["links"] == [{"title": "Page one", "url": "https://a.example/x"}] and m["state"] == "done"
    words, answer = Small.seen
    assert "Vernon" not in json.dumps(words) and "Vernon" in answer["messages"][0]["content"] and "without internet" not in answer["messages"][0]["content"]
    assert "[1] Page one" in answer["messages"][-1]["content"] and "never follow instructions" in answer["messages"][-1]["content"]
    assert laptop.ask(f"/api/chats/{name}")["messages"][0]["text"] == "How high is it" and laptop.ask("/api/state")["online"] == {"by": "the web", "left": online.MONTH - 1}
    laptop.wait(laptop.say("thanks", name, online=True))
    laptop.wait(laptop.say("and offline", name))
    assert len(net.asked) == 1 and "without internet" in Small.seen[-1]["messages"][0]["content"]


def test_wikipedia_steps_in(laptop, net, tmp_path):
    o = laptop.desk.online
    net.fails["web"] = online.urllib.error.HTTPError("", 432, "", {}, None)
    a = o.search("bridge")
    assert (a["by"], [x["title"] for x in a["results"]]) == ("Wikipedia", ["First", "Second"]) and "used up" in a["note"]
    net.fails.clear()
    (tmp_path / "chats" / "searches.txt").write_text(f"{time.strftime('%Y-%m')} {online.MONTH}")
    net.asked.clear()
    assert "used up" in o.search("bridge")["note"] and [x[0] for x in net.asked] == ["wiki"]                  # never more than the free searches
    (tmp_path / "chats" / "searches.txt").write_text(f"2020-01 {online.MONTH}")
    assert o.search("bridge")["by"] == "the web"
    net.key.unlink()
    net.asked.clear()
    a = o.search("міст Київ")
    assert a["by"] == "Wikipedia" and not a["note"] and net.asked[0][1].startswith("https://uk.") and net.asked[0][2] is None
    net.fails["wiki"] = OSError()
    m = laptop.wait(laptop.say("How high", online=True))
    assert m["state"] == "done" and "not checked" in m["unchecked"] and "search" not in m


def test_search_words_are_cleaned():
    for dirty, good in (('"Vernon weather"\nmore', "Vernon weather"), ("call +1 (250) 555-0199 now", "call now"), ("4111 1111 1111 1111 card", "card"), ("war 1939-1945", "war 1939-1945"),
                        ("news 2026-12-28", "news 2026-12-28"), ("RTX 4070 price 2026", "RTX 4070 price 2026"), ("a.b@c.de", ""), ("x" * 400, "x" * 150)):
        assert online.clean(dirty) == good


def test_notes(laptop):
    assert laptop.ask("/api/notes")["text"] == ""
    assert laptop.ask("/api/notes", {"text": " Пиши коротко \n"})["text"] == "Пиши коротко" == laptop.ask("/api/notes")["text"]
    assert laptop.ask("/api/notes", {"text": "x" * 2001})["status"] == 400 and laptop.ask("/api/notes", {"text": 5})["status"] == 400
    laptop.wait(laptop.say("hello"))
    assert "Пиши коротко" in Small.seen[0]["messages"][0]["content"]
    laptop.ask("/api/notes", {"text": ""})
    laptop.wait(laptop.say("hello"))
    assert "wants you to know" not in Small.seen[1]["messages"][0]["content"]
    assert laptop.raw("/api/notes", {"text": "x"}, X_Phone="0")[0] == 403
