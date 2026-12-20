"""rag/zim_search.py on a tiny ZIM with a full-text index, and a fake /v1/rerank server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

libzim = pytest.importorskip("libzim")

from rag.zim_search import Reranker, ZimLibrary  # noqa: E402

PAGES = {
    "som": ("Self-organizing map", "A self-organizing map (Kohonen map) is trained with a "
            "neighbourhood function and a decaying learning rate. " + "Filler text. " * 300 +
            "The topographic error counts samples whose two best nodes are not neighbours."),
    "kmeans": ("K-means clustering", "K-means assigns each sample to the nearest centroid. "
               "It has no neighbourhood function."),
    "bread": ("Bread", "Bread is baked from flour and water."),
    "questions/tagged/som_page=5": ("questions/tagged/som_page=5",
                                    "neighbourhood function neighbourhood function list page"),
}


def make_zim(path, pages):
    from libzim.writer import Creator, Hint, Item, StringProvider

    class Page(Item):
        def __init__(self, p, t, c):
            super().__init__()
            self.p, self.t, self.c = p, t, c

        def get_path(self):
            return self.p

        def get_title(self):
            return self.t

        def get_mimetype(self):
            return "text/html"

        def get_contentprovider(self):
            return StringProvider(f"<html><body><p>{self.c}</p></body></html>")

        def get_hints(self):
            return {Hint.FRONT_ARTICLE: True}

    with Creator(str(path)).config_indexing(True, "eng") as c:
        c.set_mainpath(next(iter(pages)))
        for p, (t, text) in pages.items():
            c.add_item(Page(p, t, text))
    return str(path)


@pytest.fixture
def zim(tmp_path):
    return make_zim(tmp_path / "wiki.zim", PAGES)


class FakeRerank:
    """Answers /v1/rerank: scores a document by how often it says 'topographic'."""

    def __enter__(self):
        outer = self
        self.requests = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                res = [{"index": i, "relevance_score": d.lower().count("topographic") + 0.01 * i}
                       for i, d in enumerate(body["documents"])]
                data = json.dumps({"results": res}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()


def test_missing_files_are_skipped(zim, tmp_path):
    lib = ZimLibrary([zim, str(tmp_path / "nope.zim")])
    assert len(lib.sources) == 1 and lib.skipped[0][1] == "file not found"


def test_keyword_search_and_best_chunks(zim):
    lib = ZimLibrary([zim], per_source=5, chunks_per_article=1)
    hits = lib.search("neighbourhood function", k=3)
    titles = [h["title"] for h in hits]
    assert "Bread" not in titles and "Self-organizing map" in titles
    assert not any("tagged" in h["path"] for h in hits)             # listing pages skipped
    assert all(h["mode"] == "bm25" for h in hits)
    assert lib.last["candidates"] >= 2


def test_reranker_reorders_and_long_article_keeps_matching_chunk(zim):
    with FakeRerank() as fr:
        lib = ZimLibrary([zim], per_source=5, chunks_per_article=1,
                         reranker=Reranker(fr.url, "k"))
        hits = lib.search("topographic error neighbours", k=2)
    assert hits[0]["title"] == "Self-organizing map" and hits[0]["mode"] == "rerank"
    assert "topographic" in hits[0]["text"].lower()          # the right chunk of a long page
    assert fr.requests and fr.requests[0]["query"] == "topographic error neighbours"


def test_reranker_down_falls_back_to_bm25(zim):
    lib = ZimLibrary([zim], reranker=Reranker("http://127.0.0.1:9/v1", "k", timeout=2))
    hits = lib.search("neighbourhood function", k=2)
    assert hits and hits[0]["mode"] == "bm25" and "rerank_error" in lib.last


def test_agent_tool_uses_the_library(zim, tmp_path):
    import step5_agent
    box = step5_agent.Toolbox(str(tmp_path), 10, rag=ZimLibrary([zim]), rag_k=2)
    text, info = box.search_library("neighbourhood function")
    assert "Self-organizing map" in text and info["sources"] == ["wiki.zim"] * len(info["titles"])
    text, info = box.search_library("zzzz qqqq")
    assert text.startswith("No passages found")


def test_at_most_two_hits_per_source(tmp_path):
    pages = {f"p{i}": (f"argmin variant {i}", "argmin along an axis returns indices") for i in range(5)}
    a = make_zim(tmp_path / "docs.zim", pages)
    b = make_zim(tmp_path / "qa.zim", {"q": ("How to use argmin", "argmin along axis, answer")})
    hits = ZimLibrary([a, b], per_source=6).search("argmin along axis", k=4)
    by = [h["zim"] for h in hits]
    assert by.count("docs.zim") == 2 and "qa.zim" in by


def test_short_query_keeps_key_words():
    from rag.zim_search import short_query
    q = "topographic error self-organizing map definition first and second best matching units"
    assert short_query(q) == "topographic error self-organizing map"


def test_off_topic_hits_are_dropped(zim):
    with FakeRerank() as fr:
        lib = ZimLibrary([zim], per_source=5, chunks_per_article=1,
                         reranker=Reranker(fr.url, "k"), min_score=0.5)
        hits = lib.search("topographic error map", k=4)
    assert hits and all(h["score"] >= 0.5 for h in hits)


def test_long_query_retries_with_key_words(zim):
    lib = ZimLibrary([zim], per_source=5, chunks_per_article=1, min_candidates=50)
    lib.search("what is the neighbourhood function in a self-organizing map exactly", k=2)
    assert lib.last.get("short_query") == "neighbourhood function self-organizing map"
