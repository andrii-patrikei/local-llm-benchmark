import json
import os

import pytest

import rag.openalex as oa
from rag.openalex import PaperLibrary, abstract_from_index, fetch, tei_sections

TEI_DOC = b"""<?xml version="1.0"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><profileDesc><abstract>
<p>We compare quality measures for self-organizing maps.</p></abstract></profileDesc></teiHeader>
<text><body>
<div><head>Topographic error</head><p>The topographic error is the share of samples whose
first and second best matching units are not adjacent on the map grid.</p></div>
<div><head>Quantization error</head><p>Mean distance from each sample to its best matching unit.</p></div>
</body></text></TEI>"""


def fake_api(pages, fail=()):
    calls = []

    def get(url, timeout=60):
        calls.append(url)
        if "content.openalex.org" in url:
            wid = url.split("/works/")[1].split(".")[0]
            if wid in fail:
                raise OSError("404")
            return TEI_DOC
        cursor = url.split("cursor=")[1].split("&")[0]
        i = 0 if cursor == "%2A" else int(cursor[1:])
        nxt = f"c{i + 1}" if i + 1 < len(pages) else None
        return json.dumps({"results": pages[i], "meta": {"next_cursor": nxt}}).encode()
    return get, calls


def work(n, cites, ft):
    return {"id": f"https://openalex.org/W{n}", "display_name": f"SOM paper {n}",
            "publication_year": 2000 + n, "cited_by_count": cites, "doi": None,
            "abstract_inverted_index": {"maps": [1], "Self-organizing": [0], "quality": [2]},
            "has_content": {"pdf": ft, "grobid_xml": ft}}


def test_abstract_and_tei_parsing():
    assert abstract_from_index({"world": [1], "hello": [0]}) == "hello world"
    secs = dict(tei_sections(TEI_DOC))
    assert "adjacent" in secs["Topographic error"] and "Abstract" in secs


def test_fetch_budget_resume_and_search(tmp_path, monkeypatch):
    pages = [[work(1, 900, True), work(2, 800, False)], [work(3, 700, True), work(4, 5, True)]]
    get, calls = fake_api(pages, fail={"W4"})
    monkeypatch.setattr(oa, "_get", get)
    r = fetch("som", "self-organizing map", top=4, fulltext=5, out_root=str(tmp_path),
              key="k", per_page=2, log=lambda *a: None)
    assert r["works"] == 4 and r["fulltexts"] == 2 and r["failed"] == 1
    assert abs(r["spent"] - (2 * 0.001 + 3 * 0.01)) < 1e-9
    n = len(calls)                                           # second run: nothing new to pay for
    r2 = fetch("som", "x", top=4, fulltext=5, out_root=str(tmp_path), key="k", log=lambda *a: None)
    assert r2["fulltexts"] == 2 and len(calls) == n + 1      # only the failed W4 is retried

    lib = PaperLibrary(os.path.join(tmp_path, "som"))
    assert lib.papers == 4 and lib.fulltexts == 2
    hits = lib.candidates("topographic error adjacent best matching units")
    assert "adjacent" in hits[0]["text"] and hits[0]["zim"] == "openalex:som"
    assert "citations" in hits[0]["title"]


def test_budget_stops_downloads(tmp_path, monkeypatch):
    get, _ = fake_api([[work(1, 9, True), work(2, 8, True)]])
    monkeypatch.setattr(oa, "_get", get)
    r = fetch("b", "q", top=2, fulltext=2, budget=0.012, out_root=str(tmp_path), key="k",
              log=lambda *a: None)
    assert r["fulltexts"] == 1


def test_papers_join_the_zim_library(tmp_path, monkeypatch):
    pytest.importorskip("libzim")
    from rag.zim_search import library_from_config
    get, _ = fake_api([[work(1, 9, True)]])
    monkeypatch.setattr(oa, "_get", get)
    fetch("som", "q", top=1, fulltext=1, out_root=str(tmp_path), key="k", log=lambda *a: None)
    lib = library_from_config({"_key": "k", "library": {
        "papers": [str(tmp_path / "som"), str(tmp_path / "missing")]}})
    hits = lib.search("topographic error adjacent", k=2)
    assert hits and hits[0]["zim"] == "openalex:som"
    assert any("missing" in p for p, _ in lib.skipped)


def test_401_on_a_later_page_keeps_what_was_listed(tmp_path, monkeypatch):
    import io
    import urllib.error
    get, _ = fake_api([[work(1, 9, False)], [work(2, 8, False)]])

    def flaky(url, timeout=60):
        if "cursor=c1" in url:
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b"bad key"))
        return get(url, timeout)
    monkeypatch.setattr(oa, "_get", flaky)
    r = fetch("p", "q", top=2, fulltext=0, out_root=str(tmp_path), key="k", per_page=1,
              log=lambda *a: None)
    assert r["works"] == 1 and os.path.exists(tmp_path / "p" / "works.jsonl")


def test_bad_key_is_explained(monkeypatch):
    import io
    import urllib.error

    def deny(url, timeout=60):
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b""))
    monkeypatch.setattr(oa, "_get", deny)
    with pytest.raises(SystemExit, match="Activate"):
        oa.check_key("abc123")


def test_rate_limit_waits_and_retries(monkeypatch):
    import io
    import urllib.error
    calls, waits = [], []

    def busy(url, timeout=60):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 429, "Too Many", {}, io.BytesIO(b""))
        return b"ok"
    monkeypatch.setattr(oa, "_get", busy)
    assert oa.get_with_backoff("u", log=lambda *a: None, sleep=waits.append) == b"ok"
    assert waits == [2, 4]


def test_title_abstract_search_is_the_default(tmp_path, monkeypatch):
    get, calls = fake_api([[work(1, 9, False)]])
    monkeypatch.setattr(oa, "_get", get)
    fetch("t", "self-organizing map", top=1, fulltext=0, out_root=str(tmp_path), key="k",
          log=lambda *a: None)
    assert "search.title_and_abstract=" in calls[0]
