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


def _read_key(cfg):
    """API key from env LLM_API_KEY, else config 'api_key', else 'api_key_file'."""
    if os.environ.get("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"].strip()
    if cfg.get("api_key"):
        return cfg["api_key"].strip()
    path = os.path.expanduser(cfg.get("api_key_file", "~/.llm_key"))
    with open(path, encoding="utf-8-sig") as f:   # utf-8-sig drops a Windows BOM
        return f.read().strip()


def load_config(path=None):
    path = path or os.path.join(HERE, "config.json")
    if not os.path.exists(path):
        raise SystemExit(
            f"Missing {path}. Copy config.example.json to config.json and fill it in.")
    with open(path, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    cfg["_key"] = _read_key(cfg)
    return cfg


_THINK_PATTERNS = [
    re.compile(r"<think>.*?</think>", re.S),
    re.compile(r"<\|channel\>thought.*?<channel\|>", re.S),   # Gemma 4 thought block
]


def split_thinking(text):
    """Remove inline thinking blocks from an answer. Returns (answer, thinking)."""
    thinking = []
    for pat in _THINK_PATTERNS:
        thinking += pat.findall(text)
        text = pat.sub("", text)
    return text.strip(), "\n".join(thinking).strip()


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


def build_models(cfg):
    key = cfg["_key"]
    r, c = cfg["researcher"], cfg["coder"]
    researcher = Model("researcher", r["url"], key, r.get("model", "gemma"),
                       sampling=r.get("sampling"), extra_body=r.get("extra_body"))
    coder = Model("coder", c["url"], key, c.get("model", "qwen"),
                  sampling=c.get("sampling"), extra_body=c.get("extra_body"))
    return researcher, coder
