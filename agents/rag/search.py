"""Search an index from the command line, to check it finds sensible things.

  python -m rag.search ../../indexes/som_stats "why does my SOM quantization error go up"
  python -m rag.search ../../indexes/som_stats "chaos" -k 8
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm import load_config                      # noqa: E402
from rag.index import Index, embedder_from_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    idx = Index(args.index)
    emb = embedder_from_config(load_config())
    t = time.time()
    hits = idx.search(emb.embed_query(args.query), k=args.k)
    print(f"{len(idx.chunks)} chunks searched in {time.time() - t:.2f} s\n")
    for n, h in enumerate(hits, 1):
        print(f"[{n}] {h['score']:.3f}  {h['title']}  ({h['zim']})")
        print("     " + h["text"][:240].replace("\n", " ") + " ...\n")


if __name__ == "__main__":
    main()
