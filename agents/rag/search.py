"""Search an index from the command line, to check it finds sensible things.

  python -m rag.search ../../indexes/som_stats "why does my SOM quantization error go up"
  python -m rag.search ../../indexes/som_stats "chaos" -k 8
  python -m rag.search ../../indexes/som_stats "alpha starts at 0.1" --mode hybrid
  python -m rag.search ../../indexes/som_stats "alpha starts at 0.1" --mode compare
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
    ap.add_argument("--mode", choices=["vector", "keyword", "hybrid", "compare"],
                    default="vector", help="compare = show all three side by side")
    args = ap.parse_args()

    idx = Index(args.index)
    modes = ["vector", "keyword", "hybrid"] if args.mode == "compare" else [args.mode]
    qvec = None
    if any(m != "keyword" for m in modes):
        qvec = embedder_from_config(load_config()).embed_query(args.query)
    for mode in modes:
        t = time.time()
        hits = idx.search(qvec, k=args.k, query_text=args.query, mode=mode)
        print(f"=== {mode}: {len(idx.chunks)} chunks searched in {time.time() - t:.2f} s\n")
        for n, h in enumerate(hits, 1):
            print(f"[{n}] {h['score']:.3f}  {h['title']}  ({h['zim']})")
            if args.mode != "compare":
                print("     " + h["text"][:240].replace("\n", " ") + " ...\n")
        print()


if __name__ == "__main__":
    main()
