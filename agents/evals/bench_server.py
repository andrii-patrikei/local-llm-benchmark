"""Speed test for a model server: how fast is it with 1, 2, 4 chats at once, with short
and long histories, and with the CPU busy (like agents running scripts)?

Each request writes exactly --max-tokens tokens (ignore_eos), so runs are comparable.
A random line at the start of every prompt stops the server from reusing a cache.
Uses llama-server's own timings (prompt and generation speed per request) when given.

Usage (on the PC, Qwen server running):
  python evals/bench_server.py                          # coder from config.json
  python evals/bench_server.py --parallel 1,2,4 --context 2000,30000
  python evals/bench_server.py --cpu-load 4             # 4 busy scripts at low priority
  python evals/bench_server.py --role researcher        # Gemma on the laptop
  python evals/bench_server.py --url http://100.x.x.x:8081/v1 --model qwen
Results: printed table + results/bench/<time>.json
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import re
import sys
import threading
import time
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path.insert(0, AGENTS)
import machine  # noqa: E402

FILLER = ("The self-organizing map places similar inputs on nearby nodes. A Mandelbrot "
          "point escapes when the orbit leaves the circle of radius two. ")   # ~30 tokens


def make_prompt(context_tokens):
    reps = max(1, context_tokens // 30)
    return (f"[run {uuid.uuid4().hex}]\n" + FILLER * reps +
            "\n\nNow write a long, detailed explanation of how you would test a hypothesis "
            "about either of these topics with code. Keep writing.")


def one_request(url, key, model, prompt, max_tokens, out, i):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.7, "ignore_eos": True,
            "stream": False}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            data = json.loads(r.read().decode())
        secs = time.time() - t0
        usage = data.get("usage") or {}
        t = data.get("timings") or {}
        out[i] = {"ok": True, "seconds": round(secs, 2),
                  "prompt_tokens": usage.get("prompt_tokens"),
                  "completion_tokens": usage.get("completion_tokens"),
                  "gen_tps": round(t["predicted_per_second"], 1) if "predicted_per_second" in t
                  else round((usage.get("completion_tokens") or 0) / secs, 1),
                  "prompt_tps": round(t["prompt_per_second"], 1) if "prompt_per_second" in t else None}
    except Exception as e:
        out[i] = {"ok": False, "error": str(e)[:300], "seconds": round(time.time() - t0, 2)}


def burn(stop_at):
    """A busy 'agent script': numpy work at low priority with 2 threads."""
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
    try:
        os.nice(10)
    except (AttributeError, OSError):
        pass
    import numpy as np
    a = np.random.default_rng(0).random((400, 400))
    while time.time() < stop_at:
        a = a @ a
        a /= np.abs(a).max()


def run_case(url, key, model, n, context, max_tokens):
    prompts = [make_prompt(context) for _ in range(n)]
    out = [None] * n
    threads = [threading.Thread(target=one_request, args=(url, key, model, p, max_tokens, out, i))
               for i, p in enumerate(prompts)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    ok = [o for o in out if o and o["ok"]]
    gen = sum(o["completion_tokens"] or 0 for o in ok)
    return {"parallel": n, "context": context, "ok": len(ok), "failed": n - len(ok),
            "wall_s": round(wall, 1), "total_gen_tps": round(gen / wall, 1) if wall else 0,
            "per_chat_gen_tps": round(sum(o["gen_tps"] for o in ok) / len(ok), 1) if ok else 0,
            "prompt_tps": (round(sum(o["prompt_tps"] for o in ok if o["prompt_tps"]) /
                                 max(1, sum(1 for o in ok if o["prompt_tps"])), 1) if ok else 0),
            "prompt_tokens": ok[0]["prompt_tokens"] if ok else None,
            "errors": [o["error"] for o in out if o and not o["ok"]][:2]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", default="coder", choices=["coder", "researcher"])
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--parallel", default="1,2,4")
    ap.add_argument("--context", default="2000,30000", help="history sizes in tokens (rough)")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--cpu-load", type=int, default=0,
                    help="busy low-priority processes during the test (like agent scripts)")
    args = ap.parse_args()

    from llm import load_config
    cfg = load_config()
    url = args.url or cfg[args.role]["url"]
    model = args.model or cfg[args.role].get("model", "model")
    key = cfg["_key"]
    pars = [int(x) for x in args.parallel.split(",")]
    ctxs = [int(x) for x in args.context.split(",")]

    burners = []
    if args.cpu_load:
        stop_at = time.time() + 6 * 3600
        burners = [mp.Process(target=burn, args=(stop_at,), daemon=True)
                   for _ in range(args.cpu_load)]
        for b in burners:
            b.start()
        print(f"[cpu] {args.cpu_load} busy scripts running at low priority")

    print(f"Server {url} ({args.role}), {args.max_tokens} tokens per answer\n")
    print(f"{'chats':>5} {'history':>8} {'wall s':>7} {'total t/s':>9} {'per chat t/s':>12} "
          f"{'prompt t/s':>10} {'ok':>4}")
    results = []
    try:
        for ctx in ctxs:
            for n in pars:
                r = run_case(url, key, model, n, ctx, args.max_tokens)
                results.append(r)
                print(f"{r['parallel']:>5} {r['prompt_tokens'] or ctx:>8} {r['wall_s']:>7} "
                      f"{r['total_gen_tps']:>9} {r['per_chat_gen_tps']:>12} "
                      f"{r['prompt_tps'] or '-':>10} {r['ok']:>2}/{n}"
                      + (f"  errors: {r['errors']}" if r["errors"] else ""), flush=True)
    finally:
        for b in burners:
            b.terminate()

    out_dir = os.path.join(AGENTS, "results", "bench")
    os.makedirs(out_dir, exist_ok=True)
    name = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{args.role}" + \
        (f"_cpu{args.cpu_load}" if args.cpu_load else "")
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump({"url": re.sub(r"//[^:/]+", "//host", url), "role": args.role, "max_tokens": args.max_tokens,
                   "cpu_load": args.cpu_load, "clock_limit_ghz": machine.limit_ghz(),        # of the machine this script runs on
                   "results": results}, f, indent=2)
    print(f"\nSaved: results/bench/{name}.json")


if __name__ == "__main__":
    main()
