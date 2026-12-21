"""Scientific papers for the offline library, from OpenAlex.

OpenAlex is a free catalogue of ~480M papers. We download once, while online,
then everything is searched offline like the ZIMs:

  works.jsonl   the most cited papers for a topic: title, year, citations, DOI
                and the abstract (OpenAlex stores it as an "inverted index")
  text/W*.json  full text of the open-access ones that OpenAlex has parsed with
                Grobid (TEI XML): sections with headings and paragraphs

Costs (free API key = $1 of use per day, 2026 prices): one search page of
200 works $0.001, one full-text file $0.01. So 500 abstracts + 80 full texts is
about $0.80. The script counts and stops at --budget; run it again the next day
and it only downloads what is missing.

The search words must be in the title or abstract (--field all also searches
full texts, which pulls in big reviews that only mention the topic once).

Key: env OPENALEX_API_KEY, else ~/LLMs/servers/openalex_key.txt
(free at openalex.org/settings/api; never put it in config.json or git).

Fetch (PC terminal, online):
  python -m rag.openalex fetch --name som \
      --search '"self-organizing map" OR "self-organising map" OR "Kohonen map"' \
      --top 500 --fulltext 80
Search what you have:
  python -m rag.openalex search som "topographic error definition"

Then add the folder to config.json "library": {"papers": ["~/LLMs/papers/som"], ...}
and rag.zim_search / step5_agent --library use it together with the ZIMs.
"""
import argparse
import gzip
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from rag.index import BM25
from rag.zim_text import chunk_text

API = "https://api.openalex.org"
CONTENT = "https://content.openalex.org"
PAPERS_DIR = "~/LLMs/papers"
COST_SEARCH_PAGE = 0.001
COST_CONTENT = 0.01
TEI = "{http://www.tei-c.org/ns/1.0}"


# ------------------------------------------------------------------ helpers
def read_key():
    if os.environ.get("OPENALEX_API_KEY"):
        return os.environ["OPENALEX_API_KEY"].strip()
    path = os.path.expanduser("~/LLMs/servers/openalex_key.txt")
    if os.path.exists(path):
        return open(path, encoding="utf-8").read().strip().strip('"')
    raise SystemExit("No OpenAlex key: put it in ~/LLMs/servers/openalex_key.txt "
                     "(free at openalex.org/settings/api) or set OPENALEX_API_KEY.")


def _get(url, timeout=60):
    """GET -> bytes (gzip undone). Replaced in tests."""
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip",
                                               "User-Agent": "local-llm-benchmark/agents"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def short_id(work_id):
    return work_id.rstrip("/").rsplit("/", 1)[-1]


def abstract_from_index(inv):
    """OpenAlex abstract_inverted_index {word: [positions]} -> plain text."""
    if not inv:
        return ""
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def has_fulltext(work):
    hc = work.get("has_content") or {}
    if isinstance(hc, dict):
        return bool(hc.get("grobid_xml") or hc.get("grobid-xml") or hc.get("xml"))
    return False


def tei_sections(xml_bytes):
    """Grobid TEI XML -> [(heading, text), ...] for the abstract and the body."""
    root = ET.fromstring(xml_bytes)

    def text_of(el):
        return " ".join(" ".join(el.itertext()).split())

    out = []
    for ab in root.iter(TEI + "abstract"):
        t = text_of(ab)
        if t:
            out.append(("Abstract", t))
    body = root.find(f".//{TEI}text/{TEI}body")
    if body is not None:
        for div in body.iter(TEI + "div"):
            head = div.find(TEI + "head")
            paras = [text_of(p) for p in div.findall(TEI + "p")]
            paras += [text_of(f) for f in div.findall(TEI + "formula")]
            t = " ".join(p for p in paras if p)
            if t:
                out.append((text_of(head) if head is not None else "", t))
    return out


def get_with_backoff(url, tries=8, log=print, sleep=time.sleep, state=None):
    """GET, waiting after "429 Too Many Requests": the server's Retry-After if it
    sends one, else 2, 4, 8, ... s. state["wait"] keeps the last wait, so the
    caller can slow down for the next files instead of hitting the limit again."""
    for n in range(tries):
        try:
            return _get(url, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code != 429 or n == tries - 1:
                raise
            wait = 2 ** (n + 1)
            ra = (e.headers or {}).get("Retry-After") if hasattr(e, "headers") else None
            if ra and str(ra).isdigit():
                wait = max(wait, int(ra))
            if state is not None:
                state["wait"] = wait
            log(f"[openalex] rate limited, waiting {wait} s")
            sleep(wait)


def check_key(key):
    """Ask OpenAlex whether the key works, before spending anything."""
    try:
        data = json.loads(_get(f"{API}/rate-limit?api_key={key}"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit(
                f"OpenAlex says the key is not valid (HTTP {e.code}). Check that\n"
                "  1. you clicked the 'Activate your OpenAlex API key' link in the email,\n"
                "  2. the file holds only the key from openalex.org/settings/api,\n"
                f"     it has {len(key)} characters and starts with {key[:3]!r}.")
        raise
    return data


# ------------------------------------------------------------------ fetch
def fetch(name, search, top=500, fulltext=80, budget=0.9, out_root=PAPERS_DIR,
          key=None, per_page=200, extra_filter="", log=print, field="title_abstract", pause=0.3):
    if key is None:
        key = read_key()
        info = check_key(key)
        log(f"[openalex] key OK: {json.dumps(info)[:200]}")
    folder = os.path.join(os.path.expanduser(out_root), name)
    os.makedirs(os.path.join(folder, "text"), exist_ok=True)
    spent = 0.0

    works_path = os.path.join(folder, "works.jsonl")
    works = []
    if os.path.exists(works_path):
        works = [json.loads(l) for l in open(works_path, encoding="utf-8") if l.strip()]
        if len(works) < top:
            log(f"[openalex] only {len(works)} of {top} works saved before, listing again")
            works = []
        else:
            log(f"[openalex] {len(works)} works already in {works_path} (delete it to refetch)")
    if not works:
        cursor = "*"
        filt = "type:article|review|book-chapter|preprint" + (f",{extra_filter}" if extra_filter else "")
        while len(works) < top and cursor:
            if spent + COST_SEARCH_PAGE > budget:
                log("[openalex] budget reached while listing")
                break
            param = "search" if field == "all" else "search.title_and_abstract"
            q = {param: search, "sort": "cited_by_count:desc", "filter": filt,
                 "per_page": min(per_page, top - len(works)),
                 "cursor": cursor, "api_key": key}
            try:
                data = json.loads(_get(f"{API}/works?" + urllib.parse.urlencode(q)))
            except urllib.error.HTTPError as e:
                log(f"[openalex] listing stopped at {len(works)} works: HTTP {e.code} "
                    f"{e.read()[:200]!r}")
                break
            spent += COST_SEARCH_PAGE
            for w in data.get("results", []):
                works.append({
                    "id": short_id(w["id"]),
                    "title": w.get("display_name") or w.get("title") or "",
                    "year": w.get("publication_year"),
                    "cited_by": w.get("cited_by_count", 0),
                    "doi": w.get("doi"),
                    "abstract": abstract_from_index(w.get("abstract_inverted_index")),
                    "fulltext_available": has_fulltext(w),
                })
            cursor = (data.get("meta") or {}).get("next_cursor")
            if not data.get("results"):
                break
            log(f"[openalex] listed {len(works)} works (${spent:.3f})")
        works = works[:top]
        with open(works_path, "w", encoding="utf-8") as f:
            for w in works:
                f.write(json.dumps(w, ensure_ascii=False) + "\n")

    got, failed, rate = 0, 0, {}
    for w in works:
        if got >= fulltext:
            break
        if not w.get("fulltext_available"):
            continue
        path = os.path.join(folder, "text", w["id"] + ".json")
        if os.path.exists(path):
            got += 1
            continue
        if spent + COST_CONTENT > budget:
            log("[openalex] budget reached while downloading full texts")
            break
        spent += COST_CONTENT                    # count the attempt: safer for the budget
        try:
            raw = get_with_backoff(f"{CONTENT}/works/{w['id']}.grobid-xml?api_key={key}",
                                   log=log, sleep=time.sleep, state=rate)
            if rate.get("wait") and rate["wait"] > pause:
                pause = rate["wait"]               # the server wants us slower: stay slower
                log(f"[openalex] slowing down: {pause} s between downloads "
                    f"(~{round(pause * max(1, fulltext - got) / 60)} min left at most)")
            secs = tei_sections(raw)
        except urllib.error.HTTPError as e:
            failed += 1
            log(f"[openalex] {w['id']}: HTTP {e.code}")
            if e.code in (401, 402, 403, 429):
                log("[openalex] stopping downloads (key, budget or rate limit); run again later")
                break
            continue
        except Exception as e:
            failed += 1
            log(f"[openalex] {w['id']}: {str(e)[:100]}")
            continue
        if not secs:
            failed += 1
            continue
        json.dump({"id": w["id"], "sections": secs}, open(path, "w", encoding="utf-8"),
                  ensure_ascii=False)
        got += 1
        time.sleep(pause)                        # gentle: the content server rate-limits
    n_abs = sum(1 for w in works if w.get("abstract"))
    log(f"[openalex] {name}: {len(works)} works, {n_abs} with abstract, {got} full texts "
        f"({failed} failed), about ${spent:.3f} spent this run -> {folder}")
    return {"works": len(works), "abstracts": n_abs, "fulltexts": got, "failed": failed,
            "spent": round(spent, 4), "folder": folder}


# ------------------------------------------------------------------ search
class PaperLibrary:
    """Offline keyword search over a fetched folder. Same candidate format as
    ZimLibrary, so the reranker and the agent tool treat papers like any source."""

    def __init__(self, folder, per_source=6, chunks_per_article=2):
        self.folder = os.path.expanduser(folder)
        self.name = "openalex:" + os.path.basename(self.folder.rstrip("/\\"))
        self.per_source, self.chunks_per_article = per_source, chunks_per_article
        self.chunks = []
        works_path = os.path.join(self.folder, "works.jsonl")
        if not os.path.exists(works_path):
            raise FileNotFoundError(works_path)
        for line in open(works_path, encoding="utf-8"):
            if not line.strip():
                continue
            w = json.loads(line)
            title = f"{w['title']} ({w.get('year')}, {w.get('cited_by', 0)} citations)"
            tp = os.path.join(self.folder, "text", w["id"] + ".json")
            if os.path.exists(tp):
                for head, text in json.load(open(tp, encoding="utf-8"))["sections"]:
                    for c in chunk_text(text):
                        self.chunks.append({"zim": self.name, "path": w["id"], "title": title,
                                            "text": (head + ": " if head else "") + c,
                                            "fulltext": True})
            elif w.get("abstract"):
                self.chunks.append({"zim": self.name, "path": w["id"], "title": title,
                                    "text": "Abstract: " + w["abstract"], "fulltext": False})
        self.bm25 = BM25([c["title"] + " " + c["text"] for c in self.chunks]) if self.chunks else None
        self.papers = len({c["path"] for c in self.chunks})
        self.fulltexts = len({c["path"] for c in self.chunks if c["fulltext"]})

    def candidates(self, query, seen=None):
        if not self.bm25:
            return []
        seen = set() if seen is None else seen
        sc = self.bm25.scores(query)
        order = sorted(range(len(self.chunks)), key=lambda i: -sc[i])
        per_paper, out = {}, []
        for i in order:
            if sc[i] <= 0:
                break
            c = self.chunks[i]
            key = (self.name, c["path"])
            if key in seen and key not in per_paper:
                continue
            if per_paper.get(key, 0) >= self.chunks_per_article:
                continue
            if key not in per_paper and len(per_paper) >= self.per_source:
                continue
            per_paper[key] = per_paper.get(key, 0) + 1
            out.append({k: c[k] for k in ("zim", "path", "title", "text")})
        seen.update(per_paper)
        return out


def main():
    ap = argparse.ArgumentParser(description="Fetch and search OpenAlex papers offline.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--name", required=True, help="folder name under ~/LLMs/papers")
    f.add_argument("--search", required=True)
    f.add_argument("--top", type=int, default=500, help="most cited works to list")
    f.add_argument("--fulltext", type=int, default=80, help="open-access full texts to download")
    f.add_argument("--budget", type=float, default=0.9, help="stop before spending this ($)")
    f.add_argument("--filter", default="", help='extra OpenAlex filter, e.g. "publication_year:>2000"')
    f.add_argument("--out", default=PAPERS_DIR)
    f.add_argument("--field", default="title_abstract", choices=["title_abstract", "all"],
                   help="where the search words must appear (all = also full text: many "
                        "off-topic papers that only mention the topic)")
    s = sub.add_parser("search")
    s.add_argument("name")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=4)
    s.add_argument("--out", default=PAPERS_DIR)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.name, a.search, a.top, a.fulltext, a.budget, a.out, extra_filter=a.filter,
              field=a.field)
    else:
        lib = PaperLibrary(os.path.join(os.path.expanduser(a.out), a.name), per_source=a.k)
        print(f"{lib.papers} papers ({lib.fulltexts} full text), {len(lib.chunks)} passages")
        for i, c in enumerate(lib.candidates(a.query)[:a.k], 1):
            print(f"\n[{i}] {c['title']}  {c['path']}\n{c['text'][:700]}")


if __name__ == "__main__":
    main()
