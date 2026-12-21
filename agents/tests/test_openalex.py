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


def test_doi_list_drops_wrong_papers_and_reports_missing(tmp_path, monkeypatch):
    good = {**work(1, 50, True), "doi": "https://doi.org/10.1/AAA", "display_name": "Orientation columns emerge"}
    wrong = {**work(2, 9, True), "doi": "https://doi.org/10.1/bbb", "display_name": "Protein measurement"}
    stray = {**work(3, 999, True), "doi": "https://doi.org/10.1/zzz"}
    get, calls = fake_api([[stray, good, wrong]])
    monkeypatch.setattr(oa, "_get", lambda u, timeout=60: get(u + "&cursor=%2A&", timeout))
    log = []
    picks = [{"doi": "10.1/aaa", "title": "Orientation columns emerge"},
             {"doi": "10.1/bbb", "title": "Cortical feature maps"}, {"doi": "10.1/ccc", "title": "Gone"}]
    assert [w["id"] for w in oa.list_dois(picks, "k", log.append)] == ["W1"]
    assert any("skipped 10.1/bbb" in t for t in log) and any("not found: 10.1/ccc" in t for t in log)


def test_sets_share_one_budget_and_filter_only_sends_no_search(tmp_path, monkeypatch):
    sets = tmp_path / "sets.json"
    sets.write_text(json.dumps({"sets": [
        {"name": "a", "what": "", "filter": "author.id:A1", "types": "book", "top": 2, "fulltext": 2},
        {"name": "b", "what": "", "search": "maps", "top": 2, "fulltext": 2}]}))
    get, calls = fake_api([[work(1, 9, True), work(2, 8, True)]])
    monkeypatch.setattr(oa, "_get", get)
    r = oa.fetch_sets(budget=0.032, out_root=str(tmp_path), key="k", sets_file=str(sets),
                      log=lambda *a: None)
    assert r["a"]["fulltexts"] == 2 and r["b"]["fulltexts"] == 1
    assert "search" not in calls[0] and "type%3Abook%2Cauthor.id%3AA1" in calls[0]
    with pytest.raises(SystemExit, match="Unknown sets"):
        oa.fetch_sets(["nope"], key="k", sets_file=str(sets))


def test_real_sets_file_is_complete():
    sets = oa.load_sets()
    assert len({s["name"] for s in sets}) == len(sets)
    for s in sets:
        assert s["what"] and (s.get("search") or s.get("filter") or s.get("dois"))


def test_add_pdf_as_new_book_and_as_text_of_a_listed_paper(tmp_path, monkeypatch):
    page = "The best matching unit and its neighbours move towards the sample. " * 12
    monkeypatch.setattr(oa, "pdf_pages", lambda p: [page, "", page])
    q = dict(out_root=str(tmp_path), log=lambda *a: None)
    oa.add_pdf("b.pdf", "books", title="SOM Book", year=2014, **q)
    oa.add_pdf("b.pdf", "books", title="SOM Book", year=2014, **q)          # twice: still one
    lib = PaperLibrary(tmp_path / "books")
    assert lib.papers == 1 and lib.chunks[0]["title"] == "SOM Book (2014)"
    assert lib.candidates("best matching unit neighbours")[0]["text"].startswith("p. ")
    with pytest.raises(SystemExit, match="not in"):
        oa.add_pdf("b.pdf", "books", work_id="W9", **q)
    monkeypatch.setattr(oa, "pdf_pages", lambda p: ["", ""])
    with pytest.raises(SystemExit, match="OCR"):
        oa.add_pdf("scan.pdf", "books", title="Scan", **q)


def test_long_wait_stops_and_budget_follows_the_allowance(monkeypatch):
    import urllib.error
    waits = []

    def used_up(url, timeout=60):
        raise urllib.error.HTTPError(url, 429, "Too Many", {"Retry-After": "4986"}, None)
    monkeypatch.setattr(oa, "_get", used_up)
    with pytest.raises(urllib.error.HTTPError):
        oa.get_with_backoff("u", log=lambda *a: None, sleep=waits.append)
    assert waits == []
    quiet = lambda *a: None
    assert oa.cap_budget(0.9, {"rate_limit": {"daily_remaining_usd": 0.1}}, quiet) == 0.1
    assert oa.cap_budget(0.9, {"rate_limit": {"daily_remaining_usd": 1}}, quiet) == 0.9
    assert oa.cap_budget(0.9, {}, quiet) == 0.9
