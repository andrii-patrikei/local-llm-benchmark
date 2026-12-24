"""Search huge ZIM files (full Wikipedia, Stack Overflow, DevDocs) without embedding them.

Embedding all of Wikipedia would take days and tens of GB. Instead:

  1. keyword search   each ZIM's own full-text index (built into the file by Kiwix;
                      the same index the openzim-mcp tool uses), top `per_source`
                      articles per file, so Wikipedia cannot crowd out the docs
  2. best passages    each article is cut into ~220-word chunks; BM25 keeps the
                      `chunks_per_article` chunks that match the query best
  3. rerank           a reranker model (e.g. Qwen3-Reranker-0.6B on llama-server
                      --reranking) reads query + passage together and scores how
                      well the passage answers it; the top k are returned.
                      Without a reranker the BM25 order is kept.

Config (config.json, on the machine that runs the agent):
  "library": {
    "papers": ["~/LLMs/papers/som"],          # optional, from python -m rag.openalex fetch
    "zims": ["~/Kiwix/wikipedia_en_all_maxi_2026-08.zim", "~/kiwix/stackoverflow.com_en_all_2026-07.zim", ...],
    "per_source": 6, "chunks_per_article": 2,
    "reranker": {"url": "http://100.x.x.x:8085/v1", "model": "rerank"}
  }

Try it:
  python -m rag.zim_search "numpy argmin along axis returns wrong shape"
  python -m rag.zim_search "self-organizing map neighbourhood function" --no-rerank
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request

from rag.index import BM25, format_hits, is_junk
from rag.zim_text import chunk_text, html_to_text


class Reranker:
    """Client for llama-server started with --reranking (POST /v1/rerank)."""

    def __init__(self, url, key, model="rerank", timeout=120):
        self.url = url.rstrip("/")
        self.url = self.url if self.url.endswith("/v1") else self.url + "/v1"
        self.key, self.model, self.timeout = key, model, timeout

    def scores(self, query, documents):
        body = json.dumps({"model": self.model, "query": query, "documents": documents,
                           "top_n": len(documents)}).encode()
        req = urllib.request.Request(self.url + "/rerank", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode())
        out = [0.0] * len(documents)
        for row in data.get("results", data.get("data", [])):
            out[row["index"]] = float(row.get("relevance_score", row.get("score", 0.0)))
        return out


def _results(search, n):
    """libzim >= 3.x: get_results; older: getResults. Items are SearchResult or str."""
    get = getattr(search, "get_results", None) or getattr(search, "getResults")
    for r in get(0, n):
        yield r if isinstance(r, str) else r.path


class ZimLibrary:
    def __init__(self, zims, per_source=6, chunks_per_article=2, reranker=None,
                 max_article_words=6000, max_hits_per_source=2, min_score=0.05,
                 min_candidates=8, extra=None):
        from libzim.reader import Archive
        self.sources, self.skipped = [], []
        for p in zims:
            path = os.path.expanduser(p)
            if not os.path.exists(path):
                self.skipped.append((p, "file not found"))
                continue
            a = Archive(path)
            if not a.has_fulltext_index:
                self.skipped.append((p, "no full-text index inside"))
                continue
            self.sources.append((os.path.basename(path), a))
        self.per_source = per_source
        self.chunks_per_article = chunks_per_article
        self.reranker = reranker
        self.max_article_words = max_article_words
        self.max_hits_per_source = max_hits_per_source   # mix docs, Q&A and Wikipedia
        self.min_score = min_score          # reranker scores below this are off-topic
        self.min_candidates = min_candidates  # fewer -> retry with a shorter query
        self.extra = list(extra or [])        # other sources, e.g. OpenAlex papers
        self.last = {}

    def candidates(self, query, seen=None):
        """Keyword hits from every ZIM, cut into the best-matching passages."""
        from libzim.search import Query, Searcher
        out = []
        seen = set() if seen is None else seen
        for name, a in self.sources:
            try:
                s = Searcher(a).search(Query().set_query(query))
                paths = list(_results(s, self.per_source))
            except Exception as e:                    # broken index, odd query, ...
                self.last.setdefault("errors", []).append(f"{name}: {str(e)[:120]}")
                continue
            for path in paths:
                if (name, path) in seen:
                    continue
                seen.add((name, path))
                if is_junk({"path": path, "title": ""}):
                    continue                          # tag lists, "page=5" listings
                try:
                    entry = a.get_entry_by_path(path)
                    if entry.is_redirect:
                        entry = entry.get_redirect_entry()
                    if is_junk({"path": entry.path, "title": entry.title or ""}):
                        continue
                    item = entry.get_item()
                    if not item.mimetype.startswith("text/html"):
                        continue
                    text = html_to_text(bytes(item.content).decode("utf-8", "replace"))
                except Exception:
                    continue
                words = text.split()
                text = " ".join(words[:self.max_article_words])
                chunks = chunk_text(text) if text else []
                if not chunks:
                    continue
                if len(chunks) > self.chunks_per_article:
                    sc = BM25(chunks).scores(query)
                    best = sorted(range(len(chunks)), key=lambda i: -sc[i])[:self.chunks_per_article]
                    chunks = [chunks[i] for i in sorted(best)]
                for c in chunks:
                    out.append({"zim": name, "path": path, "title": entry.title or path, "text": c})
        for src in self.extra:
            try:
                out += src.candidates(query, seen)
            except Exception as e:
                self.last.setdefault("errors", []).append(f"{src.name}: {str(e)[:120]}")
        return out

    def search(self, query, k=4):
        t0 = time.time()
        self.last = {"query": query}
        seen = set()
        cands = self.candidates(query, seen)
        short = short_query(query)
        if len(cands) < self.min_candidates and short and short != query:
            # long questions match few pages in keyword search: retry with the key words
            cands += self.candidates(short, seen)
            self.last["short_query"] = short
        self.last["candidates"] = len(cands)
        self.last["keyword_seconds"] = round(time.time() - t0, 2)
        if not cands:
            return []
        how = "bm25"
        if self.reranker is not None:
            t1 = time.time()
            try:
                docs = [f"{c['title']}\n{c['text']}" for c in cands]
                scores = self.reranker.scores(query, docs)
                how = "rerank"
            except Exception as e:
                self.last["rerank_error"] = str(e)[:200]
                scores = None
            self.last["rerank_seconds"] = round(time.time() - t1, 2)
        if how == "bm25":
            scores = BM25([c["title"] + " " + c["text"] for c in cands]).scores(query).tolist()
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        hits, per_page, per_zim = [], {}, {}
        for i in order:
            c = cands[i]
            key = (c["zim"], c["path"])
            if how == "rerank" and self.min_score and scores[i] < self.min_score:
                break                                     # the rest are off-topic too
            if per_page.get(key, 0) >= 1:                 # one passage per article
                continue
            if self.max_hits_per_source and per_zim.get(c["zim"], 0) >= self.max_hits_per_source:
                continue                                  # e.g. not 4x numpy argmin variants
            per_page[key] = 1
            per_zim[c["zim"]] = per_zim.get(c["zim"], 0) + 1
            hits.append({**c, "score": round(float(scores[i]), 4), "mode": how})
            if len(hits) >= k:
                break
        self.last["ranking"] = how
        self.last["seconds"] = round(time.time() - t0, 2)
        return hits


_STOP = set("""a an the of in on at to for from by with and or not is are be been was were
what which how why when does do did can could should would will this that these those it its
first second than then as into about between over under per vs versus""".split())


def short_query(query, n=4):
    """The first n content words of a long query, e.g. for keyword search."""
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", query)
             if w.lower() not in _STOP]
    return " ".join(words[:n])


def library_from_config(cfg, use_reranker=True):
    lib = cfg.get("library")
    if not lib or not (lib.get("zims") or lib.get("papers")):
        raise SystemExit('config.json has no "library" section with "zims" or "papers" '
                         '(see config.pc.example.json)')
    rr = None
    if use_reranker and lib.get("reranker"):
        r = lib["reranker"]
        rr = Reranker(r["url"], cfg["_key"], r.get("model", "rerank"))
    from rag.openalex import PaperLibrary
    extra, skipped = [], []
    for folder in lib.get("papers", []):
        try:
            extra.append(PaperLibrary(folder, per_source=lib.get("per_source", 6),
                                      chunks_per_article=lib.get("chunks_per_article", 2)))
        except FileNotFoundError:
            skipped.append((folder, "no works.jsonl (run python -m rag.openalex fetch)"))
    z = ZimLibrary(lib.get("zims", []), per_source=lib.get("per_source", 6),
                      chunks_per_article=lib.get("chunks_per_article", 2), reranker=rr,
                      max_hits_per_source=lib.get("max_hits_per_source", 2),
                      min_score=lib.get("min_score", 0.05), extra=extra)
    z.skipped += skipped
    return z


def reader(lib, k=3):
    """A function for a tool of an agent: query -> (the best passages as text, {"found", "ranking", "seconds"}). Several chats may ask at the
    same time, they wait for each other. A search never ends the work of an agent, a mistake becomes an answer."""
    lock = threading.Lock()

    def read(query):
        with lock:
            try:
                hits = lib.search(query, k=k)
            except Exception as e:
                return f"The search did not work: {type(e).__name__}: {str(e)[:200]}", {"found": [], "ranking": "error", "seconds": 0.0}
            if "rerank_error" in lib.last:                # the laptop is off now: do not wait for it in every search
                lib.reranker = None
            about = {"found": [f"{h['title']} ({h['zim']})" for h in hits], "ranking": lib.last.get("ranking", "nothing"), "seconds": lib.last.get("seconds", lib.last.get("keyword_seconds", 0.0))}
        return format_hits(hits) or "Nothing found. Try fewer or other key words.", about
    return read


def main():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from llm import load_config
    ap = argparse.ArgumentParser(description="Keyword search in big ZIMs + reranking.")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--sanity", action="store_true",
                    help="also score two made-up passages (one on topic, one not) to see "
                         "whether the reranker separates them")
    args = ap.parse_args()
    lib = library_from_config(load_config(), use_reranker=not args.no_rerank)
    if args.sanity and lib.reranker:
        probe = [f"This passage answers the question: {args.query}. It explains it step by step.",
                 "Bread is baked from flour, water, salt and yeast in a hot oven."]
        sc = lib.reranker.scores(args.query, probe)
        print(f"reranker sanity: on-topic {sc[0]:.4f}  off-topic {sc[1]:.4f}  "
              f"({'OK, clearly separated' if sc[0] - sc[1] > 0.5 else 'WEAK separation, check the GGUF/template'})")
    for p, why in lib.skipped:
        print(f"skipped {p}: {why}")
    print(f"{len(lib.sources)} ZIMs: " + ", ".join(n for n, _ in lib.sources))
    for p in lib.extra:
        print(f"papers {p.name}: {p.papers} papers, {p.fulltexts} with full text")
    hits = lib.search(args.query, k=args.k)
    print(json.dumps({k: v for k, v in lib.last.items()}, indent=1))
    print(format_hits(hits))


if __name__ == "__main__":
    main()
