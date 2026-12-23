"""Which model answers right now? Asks the server in config.json (role "coder").

  python lora/server.py               # prints the model file, or nothing if no server runs
  python lora/server.py --wait 240    # waits until one answers
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm import build_models, load_config  # noqa: E402


def running():
    """The model file of the server, with "+ tables" if trained tables (LoRA) are loaded on top of it.
    "" if there is no server, or if it is still loading."""
    coder = build_models(load_config())[1]
    base = str(coder.client.base_url).rstrip("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(base + "/health", timeout=5):       # answers 503 while the model loads
            name = str(coder.server_info().get("model_path") or "unknown model")
    except OSError:
        return ""
    try:
        ask = urllib.request.Request(base + "/lora-adapters", headers={"Authorization": f"Bearer {coder.client.api_key}"})
        with urllib.request.urlopen(ask, timeout=5) as r:
            return " + ".join([name, *(a["path"] for a in json.loads(r.read()))])
    except (OSError, ValueError, KeyError, TypeError):
        return name


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wait", type=int, default=0, help="seconds to wait for a server")
    a = ap.parse_args()
    end = time.time() + a.wait
    while not (name := running()) and time.time() < end:
        time.sleep(2)
    if name:
        print(name)
    sys.exit(0 if name or not a.wait else 1)


if __name__ == "__main__":
    main()
