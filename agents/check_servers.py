"""
Step 1 check: are both LLM servers reachable over the home network?

Usage:
    pip install openai
    python check_servers.py

Reads the server addresses and key from config.json.
"""

import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

# Addresses and key come from config.json (see config.pc.example.json / config.laptop.example.json).
from llm import load_config
_cfg = load_config()
LAPTOP_URL = _cfg["researcher"]["url"]
PC_URL = _cfg["coder"]["url"]
API_KEY = _cfg["_key"]

laptop = OpenAI(base_url=LAPTOP_URL, api_key=API_KEY)
pc     = OpenAI(base_url=PC_URL, api_key=API_KEY)


def ask(client, model, prompt, max_tokens=200):
    """Send one prompt, return (answer, seconds, tokens_per_second)."""
    start = time.time()
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    secs = time.time() - start
    text = r.choices[0].message.content or ""
    tokens = r.usage.completion_tokens if r.usage else 0
    return text, secs, (tokens / secs if secs > 0 else 0)


def check(name, client, model):
    print(f"\n=== {name} ===")
    try:
        models = [m.id for m in client.models.list().data]
        print("Models on server:", models)
        text, secs, tps = ask(client, model, "Say hello in one short sentence.")
        print(f"Answer: {text.strip()}")
        print(f"Time: {secs:.1f}s, speed: {tps:.1f} tokens/s")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        print("Check: server running? --host 0.0.0.0? firewall port open? right IP?")
        return False


def parallel_test(client, model, n=5):
    """Send n requests at once, like 5 researcher agents."""
    print(f"\n=== Parallel test: {n} requests to Gemma at once ===")
    roles = ["statistician", "physicist", "skeptic", "biologist", "engineer"]
    prompts = [f"As a {roles[i % len(roles)]}, name one thing you'd check "
               f"first in a new time series dataset. One sentence."
               for i in range(n)]
    start = time.time()
    with ThreadPoolExecutor(n) as ex:
        results = list(ex.map(lambda p: ask(client, model, p, 80), prompts))
    total = time.time() - start
    for i, (text, secs, tps) in enumerate(results):
        print(f"  agent {i+1} ({secs:.1f}s, {tps:.1f} t/s): {text.strip()[:100]}")
    print(f"All {n} finished in {total:.1f}s total "
          f"(sum of single times: {sum(r[1] for r in results):.1f}s)")
    print("If total is much less than the sum, parallel slots are working.")


if __name__ == "__main__":
    ok_laptop = check("Laptop / Gemma", laptop, "gemma")
    ok_pc = check("PC / Qwen", pc, "qwen")
    if ok_laptop:
        parallel_test(laptop, "gemma", 5)
    print("\nStep 1 done!" if (ok_laptop and ok_pc) else "\nFix the failed server first.")
