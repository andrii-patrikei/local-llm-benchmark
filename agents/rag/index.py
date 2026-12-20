"""Meaning-based search: embed text with EmbeddingGemma 2, find nearest chunks.

An index is a folder with three files:
  vectors.npy   float16, shape (n_chunks, dims), each row length 1
  chunks.jsonl  one JSON per chunk: zim, path, title, text
  meta.json     model, dims, prefixes, counts, build date

Embeddings come from a llama-server started with --embeddings (laptop, port 8083),
through the OpenAI-compatible /v1/embeddings endpoint.

Search modes:
  vector   meaning only (EmbeddingGemma), the original behaviour
  keyword  BM25 word matching only (no server needed), good for exact terms
           like "topographic error", "Kohonen", "sigma"
  hybrid   both lists merged with Reciprocal Rank Fusion: a chunk ranked high
           by either method comes out on top. Usually the best of both.
"""
import json
import math
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np
from openai import OpenAI

# EmbeddingGemma is trained with task prefixes. These are the retrieval ones from
# Google's model card; they can be changed in config.json ("embedder" section).
DEFAULT_QUERY_PREFIX = "task: search result | query: "
DEFAULT_DOC_PREFIX = "title: {title} | text: "


class Embedder:
    def __init__(self, url, key, model="embed", dims=768,
                 query_prefix=DEFAULT_QUERY_PREFIX, doc_prefix=DEFAULT_DOC_PREFIX,
                 batch=32, timeout=300, max_chars=1600):
        self.client = OpenAI(base_url=url, api_key=key, timeout=timeout, max_retries=0)
        self.model, self.dims, self.batch = model, dims, batch
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        # The server takes at most ~2048 tokens per text. Dense chunks (formulas,
        # code) can exceed that even at 220 words; 1600 characters never do.
        # Only the embedding uses the cut text; the index keeps the full chunk.
        self.max_chars = max_chars

    def _embed(self, texts, retries=3):
        for attempt in range(1, retries + 1):
            try:
                r = self.client.embeddings.create(model=self.model, input=texts)
                v = np.array([d.embedding for d in sorted(r.data, key=lambda d: d.index)],
                             dtype=np.float32)
                break
            except Exception as e:
                if attempt == retries:
                    raise
                print(f"  [embedder] attempt {attempt} failed: {e}")
                time.sleep(2 * attempt)
        v = v[:, :self.dims]                       # Matryoshka: keep the first dims
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
        return v

    def embed_docs(self, chunks):
        texts = [(self.doc_prefix.format(title=c["title"]) + c["text"])[:self.max_chars]
                 for c in chunks]
        return np.vstack([self._embed(texts[i:i + self.batch])
                          for i in range(0, len(texts), self.batch)])

    def embed_query(self, query):
        return self._embed([(self.query_prefix + query)[:self.max_chars]])[0]


# Listing pages, not articles: tag lists ("questions/tagged/...page=2"), "Highest
# Voted Questions" and the like. They match every query a little and answer none.
_JUNK_PATH = re.compile(r"(^|/)(questions/)?tagged/|(^|/)tags(/|$)|[?_&]page=\d")
_JUNK_TITLE = re.compile(r"^(highest voted questions|newest questions|questions tagged|"
                         r"frequent questions|unanswered questions)\b", re.I)


def is_junk(chunk):
    return bool(_JUNK_PATH.search(chunk.get("path", "")) or
                _JUNK_TITLE.search(chunk.get("title", "")) or
                chunk.get("title", "").startswith("questions/"))


_WORD = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_STOP = set("""a an and are as at be been but by can could did do does for from had has have
how i if in into is it its may might more most no not of on or so such than that the their
them then there these they this those to under up was we were what when where which while
who why will with would you your""".split())


def tokenize(text):
    """Lower-case words and numbers; keeps 'k-means', '0.1', 'u-matrix' whole."""
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]


class BM25:
    """Plain BM25 over chunk title + text, built in memory (no extra packages)."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)          # word -> [(doc, count)]
        self.lengths = []
        for i, d in enumerate(docs):
            toks = tokenize(d)
            self.lengths.append(len(toks))
            for w, n in Counter(toks).items():
                self.postings[w].append((i, n))
        self.n = len(docs)
        self.avg = (sum(self.lengths) / self.n) if self.n else 1.0
        self.idf = {w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
                    for w, p in self.postings.items()}

    def scores(self, query):
        s = np.zeros(self.n, dtype=np.float32)
        for w in set(tokenize(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, n in self.postings[w]:
                denom = n + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                s[i] += idf * n * (self.k1 + 1) / denom
        return s


class Index:
    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.vectors = np.load(os.path.join(folder, "vectors.npy")).astype(np.float32)
        with open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        assert len(self.chunks) == len(self.vectors), "index files do not match"
        self._bm25 = None

    @property
    def bm25(self):
        if self._bm25 is None:                     # built on first keyword search
            self._bm25 = BM25([c["title"] + " " + c["text"] for c in self.chunks])
        return self._bm25

    def search(self, query_vec=None, k=5, max_per_article=1, query_text=None,
               mode="vector", rrf_k=60, pool=50):
        """Top-k chunks, at most max_per_article per page.

        mode="vector" needs query_vec, "keyword" needs query_text, "hybrid" needs both.
        Hybrid uses Reciprocal Rank Fusion over the top `pool` of each list:
        score = 1/(rrf_k + rank_vector) + 1/(rrf_k + rank_keyword).
        """
        if mode == "vector":
            scores = self.vectors @ query_vec
            order = np.argsort(-scores)
        elif mode == "keyword":
            scores = self.bm25.scores(query_text)
            order = [i for i in np.argsort(-scores) if scores[i] > 0]
        elif mode == "hybrid":
            vec = self.vectors @ query_vec
            kw = self.bm25.scores(query_text)
            fused = defaultdict(float)
            for rank, i in enumerate(np.argsort(-vec)[:pool]):
                fused[int(i)] += 1.0 / (rrf_k + rank + 1)
            for rank, i in enumerate([j for j in np.argsort(-kw)[:pool] if kw[j] > 0]):
                fused[int(i)] += 1.0 / (rrf_k + rank + 1)
            order = sorted(fused, key=lambda i: -fused[i])
            scores = np.zeros(len(self.chunks), dtype=np.float32)
            for i, v in fused.items():
                scores[i] = v
        else:
            raise ValueError(f"unknown search mode {mode!r}")
        hits, per_page = [], {}
        junk = getattr(self, "_junk", None)
        if junk is None:
            junk = self._junk = {i for i, c in enumerate(self.chunks) if is_junk(c)}
        for i in order:
            if int(i) in junk:
                continue
            c = self.chunks[i]
            key = (c["zim"], c["path"])
            if per_page.get(key, 0) >= max_per_article:
                continue
            per_page[key] = per_page.get(key, 0) + 1
            hits.append({**c, "score": round(float(scores[i]), 4), "mode": mode})
            if len(hits) >= k:
                break
        return hits


def format_hits(hits, max_chars=1200):
    """Hits as a text block to paste into an agent prompt."""
    out = []
    for n, h in enumerate(hits, 1):
        text = h["text"][:max_chars]
        out.append(f"[{n}] {h['title']} ({h['zim']}, score {h['score']})\n{text}")
    return "\n\n".join(out)


def embedder_from_config(cfg):
    e = cfg["embedder"]
    return Embedder(e["url"], cfg["_key"], model=e.get("model", "embed"),
                    dims=e.get("dims", 768),
                    query_prefix=e.get("query_prefix", DEFAULT_QUERY_PREFIX),
                    doc_prefix=e.get("doc_prefix", DEFAULT_DOC_PREFIX),
                    batch=e.get("batch", 32), max_chars=e.get("max_chars", 1600))
