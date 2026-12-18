"""The model client: keys, thinking blocks, tool calls, server info."""
import json

import llm
from conftest import tool_call
from step2_one_hypothesis import extract_code, extract_json, parse_result


def test_clean_key():
    assert llm._clean_key('  "abc123"\n') == "abc123"
    assert llm._clean_key("'abc'") == "abc"
    assert llm._clean_key("abc") == "abc"


def test_load_config_reads_key_file(config_file):
    config_file("http://127.0.0.1:1/v1")
    cfg = llm.load_config()
    assert cfg["_key"] == "test-key"                 # quotes in the file are stripped


def test_split_thinking():
    ans, th = llm.split_thinking("<think>hmm</think>The answer.")
    assert ans == "The answer." and th == "hmm"


def test_extract_helpers():
    assert extract_json('Sure: ```json\n{"a": {"b": 1}}\n``` done') == {"a": {"b": 1}}
    assert extract_json("no json here") is None
    assert extract_code("text\n```python\nprint(1)\n```\n") == "print(1)\n"
    assert parse_result('x\nRESULT: {"verdict": "SUPPORTED"}\n')["verdict"] == "SUPPORTED"
    assert parse_result("RESULT: not json")["verdict"] == "BAD_RESULT_LINE"


def test_chat_and_key_sent(fake_server):
    with fake_server(lambda b, s: {"role": "assistant", "content": "<think>x</think>hello",
                                   "reasoning_content": "deep"}) as srv:
        m = llm.Model("coder", srv.url, "k1", "qwen")
        r = m.chat("sys", "hi")
    assert r["answer"] == "hello" and "deep" in r["thinking"] and "x" in r["thinking"]
    assert srv.requests[0]["_auth"] == "Bearer k1"
    assert [m["role"] for m in srv.requests[0]["messages"]] == ["system", "user"]


def test_chat_tools_native_call(fake_server):
    with fake_server(lambda b, s: tool_call("run_python", {"code": "print(1)"})) as srv:
        m = llm.Model("coder", srv.url, "k", "qwen")
        r = m.chat_tools([{"role": "user", "content": "go"}], tools=[])
    assert r["tool_calls"][0]["name"] == "run_python"
    assert json.loads(r["tool_calls"][0]["arguments_text"]) == {"code": "print(1)"}
    assert r["message"]["tool_calls"][0]["function"]["name"] == "run_python"


def test_chat_tools_text_fallback(fake_server):
    text = 'Let me check.<tool_call>{"name": "read_file", "arguments": {"name": "som_lab.py"}}</tool_call>'
    with fake_server(lambda b, s: {"role": "assistant", "content": text}) as srv:
        r = llm.Model("coder", srv.url, "k", "qwen").chat_tools([{"role": "user", "content": "x"}], [])
    assert r["tool_calls"][0]["name"] == "read_file"
    assert "<tool_call>" not in r["answer"]


def test_reasoning_kept_in_history(fake_server):
    with fake_server(lambda b, s: {"role": "assistant", "content": "ok",
                                   "reasoning_content": "plan"}) as srv:
        r = llm.Model("coder", srv.url, "k", "qwen").chat_tools([{"role": "user", "content": "x"}], [])
    assert r["message"]["reasoning_content"] == "plan"


def test_server_info(fake_server):
    with fake_server(lambda b, s: {"role": "assistant", "content": ""}) as srv:
        info = llm.Model("coder", srv.url, "k", "qwen").server_info()
    assert info["model_path"] == "/models/fake.gguf" and info["n_ctx"] == 4096
    bad = llm.Model("coder", "http://127.0.0.1:9/v1", "k", "qwen").server_info()
    assert "error" in bad                              # never crashes a run
