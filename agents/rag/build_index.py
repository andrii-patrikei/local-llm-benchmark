"""Build a meaning-based search index from Kiwix ZIM files.

Run from the agents/ folder:

  # 1. Look before you build: how many articles match, and a few titles
  python -m rag.build_index --zim /path/stats.stackexchange.com_en_all.zim \
      --keywords-file rag/keywords_som.txt --scan-only

  # 2. Build (embeddings from the laptop's EmbeddingGemma server)
  python -m rag.build_index --zim /path/stats.stackexchange.com_en_all.zim \
      --keywords-file rag/keywords_som.txt --max-articles 3000 --out ../../indexes/som_stats

Several --zim files can be given; each is filtered with the same keywords.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # agents/ on the path

from rag.zim_text import chunk_text, iter_articles, zim_info   # noqa: E402

# Indexes live outside the repo: <LLMs root>/indexes/ (LLMs/local-llm-benchmark/agents/rag)
LLMS_ROOT = os.environ.get("LLMS_ROOT") or os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_OUT = os.path.join(LLMS_ROOT, "indexes", "default")


def read_keywords(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def read_chunks(args, keywords):
    """Read matching articles from the ZIMs and cut them into chunks."""
    chunks, articles = [], 0
    t0 = time.time()
    for zp in args.zim:
        info = zim_info(zp)
        print(f"{os.path.basename(zp)}: {info['articles']:,} articles")
        n_here = 0
        for art in iter_articles(zp, keywords=keywords, limit=args.max_articles,
                                 path_prefix=args.path_prefix,
                                 keywords_in_title_only=args.title_only):
            n_here += 1
            if args.scan_only and n_here <= 15:
                print(f"   - {art['title'][:90]}")
            for c in chunk_text(art["text"], words=args.chunk_words)[:args.max_chunks_per_article]:
                chunks.append({"zim": art["zim"], "path": art["path"],
                               "title": art["title"], "text": c})
            if n_here % 200 == 0:
                print(f"   ... {n_here} articles, {len(chunks)} chunks "
                      f"({time.time() - t0:.0f} s)")
        articles += n_here
        print(f"   matched {n_here} articles")
    print(f"total: {articles} articles -> {len(chunks)} chunks "
          f"({time.time() - t0:.0f} s to read)")
    return chunks, articles


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zim", action="append", required=True, help="ZIM file (repeatable)")
    ap.add_argument("--keywords", nargs="*", default=None)
    ap.add_argument("--keywords-file")
    ap.add_argument("--title-only", action="store_true",
                    help="match keywords in titles only (faster, stricter)")
    ap.add_argument("--path-prefix", default=None,
                    help='only entries whose path starts with this, e.g. "questions/"')
    ap.add_argument("--max-articles", type=int, default=2000, help="per ZIM")
    ap.add_argument("--chunk-words", type=int, default=220)
    ap.add_argument("--max-chunks-per-article", type=int, default=6)
    ap.add_argument("--scan-only", action="store_true",
                    help="count matches and show titles, no embedding")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="index folder (default: <LLMs>/indexes/default)")
    args = ap.parse_args()

    keywords = list(args.keywords or [])
    if args.keywords_file:
        keywords += read_keywords(args.keywords_file)
    keywords = keywords or None

    emb = cfg = None
    if not args.scan_only:
        # Check the embedding server FIRST, so we don't read for minutes and then fail.
        from llm import load_config
        from rag.index import embedder_from_config
        cfg = load_config()
        emb = embedder_from_config(cfg)
        try:
            emb.embed_query("test")
            print(f"embedding server OK at {cfg['embedder']['url']}")
        except Exception as e:
            sys.exit(f"Cannot reach the embedding server at {cfg['embedder']['url']}: {e}\n"
                     "Start it first (servers/laptop/start_embed.bat) and wait for 'listening'.")

    # 1. Collect articles and chunks (or reuse the ones read last time) ---------
    cache = os.path.join(args.out, "chunks.jsonl")
    if not args.scan_only and os.path.exists(cache) and \
            not os.path.exists(os.path.join(args.out, "vectors.npy")):
        with open(cache, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        articles = len({(c["zim"], c["path"]) for c in chunks})
        print(f"reusing {len(chunks)} chunks already read into {cache} "
              f"(delete that file to read the ZIMs again)")
    else:
        chunks, articles = read_chunks(args, keywords)
    if args.scan_only or not chunks:
        return

    # save the chunks now, so a failed embedding run can be resumed without reading again
    os.makedirs(args.out, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 2. Embed --------------------------------------------------------------------
    vecs = []
    t1 = time.time()
    step = emb.batch * 8
    for i in range(0, len(chunks), step):
        vecs.append(emb.embed_docs(chunks[i:i + step]))
        done = min(i + step, len(chunks))
        rate = done / (time.time() - t1)
        eta = (len(chunks) - done) / rate if rate else 0
        print(f"embedded {done}/{len(chunks)}  ({rate:.0f} chunks/s, ~{eta / 60:.1f} min left)")
    V = np.vstack(vecs).astype(np.float16)

    # 3. Save ---------------------------------------------------------------------
    np.save(os.path.join(args.out, "vectors.npy"), V)
    meta = {"built": dt.datetime.now().isoformat(timespec="seconds"),
            "zims": [os.path.basename(z) for z in args.zim], "keywords": keywords,
            "articles": articles, "chunks": len(chunks), "dims": int(V.shape[1]),
            "embedder": {k: v for k, v in cfg["embedder"].items()},
            "embed_seconds": round(time.time() - t1, 1)}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    mb = V.nbytes / 1e6
    print(f"saved {args.out}: {len(chunks)} chunks x {V.shape[1]} dims ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
