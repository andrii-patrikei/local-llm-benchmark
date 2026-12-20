"""Keyword (BM25) and hybrid search in rag/index.py, on a tiny fake index."""
import json

import numpy as np

from rag.index import BM25, Index, tokenize


def make_index(tmp_path, chunks, vectors):
    v = np.asarray(vectors, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    np.save(tmp_path / "vectors.npy", v.astype(np.float16))
    with open(tmp_path / "chunks.jsonl", "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            f.write(json.dumps({"zim": "z", "path": c.get("path", f"p{i}"), **{k: v for k, v in c.items() if k != "path"}}) + "\n")
    (tmp_path / "meta.json").write_text("{}")
    return Index(str(tmp_path))


CHUNKS = [
    {"title": "Q-learning rate", "text": "the learning rate alpha in reinforcement learning"},
    {"title": "Kohonen map", "text": "self-organizing map topographic error and quantization error"},
    {"title": "Adam", "text": "adam optimizer exponential decay of the learning rate"},
    {"title": "SOM training", "text": "kohonen som learning rate alpha starts at 0.5 and decays"},
]
VECS = [[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0], [0.2, 0.8, 0.1]]


def test_tokenize_keeps_terms_whole():
    assert tokenize("The U-matrix of a k-means run, alpha=0.1") == \
        ["u-matrix", "k-means", "run", "alpha", "0.1"]


def test_bm25_prefers_rare_matching_words():
    bm = BM25([c["title"] + " " + c["text"] for c in CHUNKS])
    s = bm.scores("kohonen topographic error")
    assert int(np.argmax(s)) == 1
    assert s[0] == 0                                   # no shared words


def test_keyword_mode_needs_no_vector(tmp_path):
    idx = make_index(tmp_path, CHUNKS, VECS)
    hits = idx.search(None, k=2, query_text="kohonen som alpha", mode="keyword")
    assert hits[0]["title"] == "SOM training" and hits[0]["mode"] == "keyword"


def test_hybrid_lifts_a_chunk_both_methods_like(tmp_path):
    idx = make_index(tmp_path, CHUNKS, VECS)
    q = np.array([1, 0, 0], dtype=np.float32)          # meaning: "learning rate" (RL/Adam side)
    vec = [h["title"] for h in idx.search(q, k=4)]
    hyb = [h["title"] for h in idx.search(q, k=4, query_text="kohonen som alpha 0.5",
                                          mode="hybrid")]
    assert vec[0] == "Q-learning rate"
    assert hyb.index("SOM training") < vec.index("SOM training")


def test_vector_mode_unchanged_for_old_callers(tmp_path):
    idx = make_index(tmp_path, CHUNKS, VECS)
    hits = idx.search(np.array([0, 1, 0], dtype=np.float32), k=1)
    assert hits[0]["title"] == "Kohonen map"


def test_listing_pages_are_never_returned(tmp_path):
    chunks = CHUNKS + [{"title": "Highest Voted 'self-organizing-maps' Questions",
                        "text": "kohonen som alpha kohonen som", "path": "questions/tagged/self-organizing-maps"},
                       {"title": "questions/tagged/som_page=2", "text": "kohonen som alpha",
                        "path": "questions/tagged/som_page=2"}]
    idx = make_index(tmp_path, chunks, VECS + [[0.2, 0.8, 0.1], [0.2, 0.8, 0.1]])
    titles = [h["title"] for h in idx.search(None, k=6, query_text="kohonen som alpha", mode="keyword")]
    assert titles and not any("Highest Voted" in t or t.startswith("questions/") for t in titles)
