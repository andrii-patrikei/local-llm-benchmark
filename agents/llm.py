"""Thin helpers around the two llama-server endpoints (OpenAI-compatible API).

- load_config(): reads config.json (never committed) and the API key
- Model.chat(): one request with retries, returns answer, thinking, tokens, time
"""
import json
import os
import re
import time

from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))


def _clean_key(k):
    """Strip spaces, newlines and surrounding quotes (a pasted "key" keeps them)."""
    return k.strip().strip('"').strip("'").strip()


def _read_key(cfg):
    """API key from env LLM_API_KEY, else config 'api_key', else 'api_key_file'
    (default ~/LLMs/servers/llm_key.txt)."""
    if os.environ.get("LLM_API_KEY"):
        return _clean_key(os.environ["LLM_API_KEY"])
    if cfg.get("api_key"):
        return _clean_key(cfg["api_key"])
    path = os.path.expanduser(cfg.get("api_key_file", "~/LLMs/servers/llm_key.txt"))
    with open(path, encoding="utf-8-sig") as f:   # utf-8-sig drops a Windows BOM
        return _clean_key(f.read())


def load_config(path=None):
    """config.json next to this file, or the file named by AGENTS_CONFIG (used by tests)."""
    path = path or os.environ.get("AGENTS_CONFIG") or os.path.join(HERE, "config.json")
    if not os.path.exists(path):
        raise SystemExit(
            f"Missing {path}. Copy config.pc.example.json or config.laptop.example.json "
            "to config.json and fill it in.")
    with open(path, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    cfg["_key"] = _read_key(cfg)
    return cfg


_THINK_PATTERNS = [
    re.compile(r"<think>(.*?)</think>", re.S),
    re.compile(r"<\|channel\>thought(.*?)<channel\|>", re.S),   # Gemma 4 thought block
]


def split_thinking(text):
    """Remove inline thinking blocks from an answer. Returns (answer, thinking)."""
    thinking = []
    for pat in _THINK_PATTERNS:
        thinking += [t.strip() for t in pat.findall(text)]
        text = pat.sub("", text)
    return text.strip(), "\n".join(thinking).strip()


def whole_arguments(text):
    """The arguments of a tool call for the history. A call that was cut off in the middle is broken JSON, and llama-server refuses every later
    request of a chat that has such a piece in its history (error 500, "Failed to parse tool call arguments as JSON")."""
    try:
        return text if isinstance(json.loads(text), dict) else "{}"
    except ValueError:
        return "{}"


class Model:
    def __init__(self, name, url, key, model, sampling=None, extra_body=None,
                 timeout=600):
        self.name = name
        self.model = model
        self.sampling = sampling or {}
        self.extra_body = extra_body or {}
        self.client = OpenAI(base_url=url, api_key=key, timeout=timeout,
                             max_retries=0)

    def chat(self, system, user, max_tokens=4096, retries=3):
        """Send one conversation, return a dict with answer, thinking, usage, seconds."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                start = time.time()
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, max_tokens=max_tokens,
                    extra_body=self.extra_body or None, **self.sampling)
                secs = time.time() - start
                msg = r.choices[0].message
                content = msg.content or ""
                # llama-server puts separate thinking in a non-standard field
                extra = getattr(msg, "model_extra", None) or {}
                reasoning = (getattr(msg, "reasoning_content", None)
                             or extra.get("reasoning_content") or "")
                content, inline = split_thinking(content)
                reasoning = "\n".join(x for x in (reasoning, inline) if x)
                usage = r.usage
                out_tokens = usage.completion_tokens if usage else 0
                return {
                    "answer": content,
                    "thinking": reasoning,
                    "finish_reason": r.choices[0].finish_reason,
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": out_tokens,
                    "seconds": round(secs, 2),
                    "tokens_per_s": round(out_tokens / secs, 1) if secs > 0 else 0,
                }
            except Exception as e:          # network hiccup, server restart, ...
                last_err = e
                print(f"  [{self.name}] attempt {attempt} failed: {e}")
                if attempt < retries:
                    time.sleep(2 * attempt)
        raise RuntimeError(f"{self.name}: all {retries} attempts failed: {last_err}")


    def server_info(self):
        """What the server says about itself (llama-server /props): model file, context,
        build. Saved with each run so later comparisons know exactly what ran."""
        import urllib.request
        base = str(self.client.base_url).rstrip("/")
        base = base[:-3] if base.endswith("/v1") else base
        try:
            req = urllib.request.Request(base + "/props",
                                         headers={"Authorization": f"Bearer {self.client.api_key}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                p = json.loads(r.read().decode())
            gen = p.get("default_generation_settings") or {}
            return {"model_path": p.get("model_path"), "build_info": p.get("build_info"),
                    "n_ctx": gen.get("n_ctx"), "total_slots": p.get("total_slots"),
                    "modalities": p.get("modalities")}
        except Exception as e:                       # older server, other backend, ...
            return {"error": str(e)[:200]}

    def chat_tools(self, messages, tools, max_tokens=16384, retries=3):
        """One turn of a tool-using conversation.

        messages: the full history so far (llama-server keeps no memory).
        Returns a dict: message (ready to append to the history), tool_calls
        (list of {id, name, arguments_text}), answer, thinking, tokens, seconds.
        """
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                start = time.time()
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=tools,
                    max_tokens=max_tokens, extra_body=self.extra_body or None,
                    **self.sampling)
                secs = time.time() - start
                break
            except Exception as e:
                last_err = e
                print(f"  [{self.name}] attempt {attempt} failed: {e}")
                if attempt < retries:
                    time.sleep(2 * attempt)
        else:
            raise RuntimeError(f"{self.name}: all {retries} attempts failed: {last_err}")

        msg = r.choices[0].message
        extra = getattr(msg, "model_extra", None) or {}
        reasoning = (getattr(msg, "reasoning_content", None)
                     or extra.get("reasoning_content") or "")
        content, inline = split_thinking(msg.content or "")
        reasoning = "\n".join(x for x in (reasoning, inline) if x)

        calls = [{"id": tc.id or f"call_{i}", "name": tc.function.name,
                  "arguments_text": tc.function.arguments or "{}"}
                 for i, tc in enumerate(msg.tool_calls or [])]
        if not calls:                       # template fallback: <tool_call>{...}</tool_call> in text
            for i, m in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
                                              content, re.S)):
                try:
                    obj = json.loads(m.group(1))
                    calls.append({"id": f"text_call_{i}", "name": obj.get("name", ""),
                                  "arguments_text": json.dumps(obj.get("arguments", {}))})
                except json.JSONDecodeError:
                    pass
            if calls:
                content = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.S).strip()

        history_msg = {"role": "assistant", "content": content}
        if reasoning:
            history_msg["reasoning_content"] = reasoning   # keeps its thinking across turns
        if calls:
            history_msg["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": whole_arguments(c["arguments_text"])}}
                for c in calls]
        usage = r.usage
        out_tokens = usage.completion_tokens if usage else 0
        return {
            "message": history_msg, "tool_calls": calls, "answer": content,
            "thinking": reasoning, "finish_reason": r.choices[0].finish_reason,
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": out_tokens, "seconds": round(secs, 2),
            "tokens_per_s": round(out_tokens / secs, 1) if secs > 0 else 0,
        }


def build_models(cfg):
    key = cfg["_key"]
    r, c = cfg["researcher"], cfg["coder"]
    researcher = Model("researcher", r["url"], key, r.get("model", "gemma"),
                       sampling=r.get("sampling"), extra_body=r.get("extra_body"))
    coder = Model("coder", c["url"], key, c.get("model", "qwen"),
                  sampling=c.get("sampling"), extra_body=c.get("extra_body"))
    return researcher, coder
