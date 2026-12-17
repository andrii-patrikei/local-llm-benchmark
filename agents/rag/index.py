"""Meaning-based search: embed text with EmbeddingGemma 2, find nearest chunks.

An index is a folder with three files:
  vectors.npy   float16, shape (n_chunks, dims), each row length 1
  chunks.jsonl  one JSON per chunk: zim, path, title, text
  meta.json     model, dims, prefixes, counts, build date

Embeddings come from a llama-server started with --embeddings (laptop, port 8083),
through the OpenAI-compatible /v1/embeddings endpoint.
"""
import json
import os
import time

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


class Index:
    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.vectors = np.load(os.path.join(folder, "vectors.npy")).astype(np.float32)
        with open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        assert len(self.chunks) == len(self.vectors), "index files do not match"

    def search(self, query_vec, k=5, max_per_article=1):
        """Top-k chunks by cosine similarity; at most max_per_article per page."""
        scores = self.vectors @ query_vec
        order = np.argsort(-scores)
        hits, per_page = [], {}
        for i in order:
            c = self.chunks[i]
            key = (c["zim"], c["path"])
            if per_page.get(key, 0) >= max_per_article:
                continue
            per_page[key] = per_page.get(key, 0) + 1
            hits.append({**c, "score": round(float(scores[i]), 4)})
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
