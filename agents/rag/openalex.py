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

More libraries (Kohonen's own papers, brain maps, iris botany; rag/library_sets.json):
  python -m rag.openalex sets                       # all sets, one shared budget
  python -m rag.openalex sets --only kohonen,brain_classics
Books and papers you have as a PDF (needs pdftotext: sudo apt install poppler-utils):
  python -m rag.openalex add-pdf book.pdf --name books --title "..." --year 2014
  python -m rag.openalex add-pdf paper.pdf --name kohonen --work-id W65738273

Then add the folder to config.json "library": {"papers": ["~/LLMs/papers/som"], ...}
and rag.zim_search / step5_agent --library use it together with the ZIMs.
"""
import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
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
SETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "library_sets.json")
TYPES = "article|review|book-chapter|preprint"
COST_SEARCH_PAGE = 0.001
COST_CONTENT = 0.01
MAX_WAIT = 300          # s; a longer "Retry-After" means: stop and run again later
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
            if wait > MAX_WAIT:
                log(f"[openalex] the server asks to wait {wait // 60} min: today's allowance is "
                    "probably used up. Stopping; run the same command later, it continues.")
                raise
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


def bare_doi(doi):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (doi or "").strip().lower())


def _record(w):
    return {"id": short_id(w["id"]),
            "title": w.get("display_name") or w.get("title") or "",
            "year": w.get("publication_year"),
            "cited_by": w.get("cited_by_count", 0),
            "doi": w.get("doi"),
            "abstract": abstract_from_index(w.get("abstract_inverted_index")),
            "fulltext_available": has_fulltext(w)}


def _words(t):
    return set(re.findall(r"[a-z]{4,}", (t or "").lower()))


def list_dois(picks, key, log=print):
    """Look up hand-picked papers [{"doi", "title"}]. A work is kept only if its DOI was
    asked for and its title shares half the expected words: a mistyped DOI then
    shows up as a warning instead of a strange paper in the library."""
    want = {bare_doi(p["doi"]): p for p in picks}
    q = {"filter": "doi:" + "|".join(want), "per_page": 100, "api_key": key}
    data = json.loads(_get(f"{API}/works?" + urllib.parse.urlencode(q)))
    out, seen = [], set()
    for w in data.get("results", []):
        d = bare_doi(w.get("doi"))
        if d not in want or d in seen:
            continue
        r, exp = _record(w), _words(want[d].get("title"))
        if exp and len(exp & _words(r["title"])) < len(exp) / 2:
            log(f"[openalex] skipped {d}: expected '{want[d]['title']}', got '{r['title']}'")
            seen.add(d)
            continue
        seen.add(d)
        out.append(r)
    for d in want:
        if d not in seen:
            log(f"[openalex] not found: {d} ({want[d].get('title')})")
    return sorted(out, key=lambda r: -(r["cited_by"] or 0))


def cap_budget(budget, info, log=print):
    """Never plan to spend more than what is left of today's free allowance."""
    left = (info.get("rate_limit") or {}).get("daily_remaining_usd")
    if isinstance(left, (int, float)) and left < budget:
        log(f"[openalex] only ${left:.3f} left today, using that instead of ${budget:.2f}")
        return max(0.0, float(left))
    return budget


# ------------------------------------------------------------------ fetch
def fetch(name, search="", top=500, fulltext=80, budget=0.9, out_root=PAPERS_DIR,
          key=None, per_page=200, extra_filter="", log=print, field="title_abstract", pause=0.3,
          types=TYPES, dois=None):
    if not (search or extra_filter or dois):
        raise SystemExit("Give --search, --filter or a DOI list.")
    if key is None:
        key = read_key()
        info = check_key(key)
        log("[openalex] key OK")
        budget = cap_budget(budget, info, log)
    folder = os.path.join(os.path.expanduser(out_root), name)
    os.makedirs(os.path.join(folder, "text"), exist_ok=True)
    spent = 0.0

    works_path = os.path.join(folder, "works.jsonl")
    works = []
    if os.path.exists(works_path):
        works = [json.loads(l) for l in open(works_path, encoding="utf-8") if l.strip()]
        if len(works) < (len(dois) if dois else top):
            log(f"[openalex] only {len(works)} of {top} works saved before, listing again")
            works = []
        else:
            log(f"[openalex] {len(works)} works already in {works_path} (delete it to refetch)")
    if not works and dois:
        works = list_dois(dois, key, log)
        spent += COST_SEARCH_PAGE
        with open(works_path, "w", encoding="utf-8") as f:
            for w in works:
                f.write(json.dumps(w, ensure_ascii=False) + "\n")
    elif not works:
        cursor = "*"
        filt = f"type:{types}" + (f",{extra_filter}" if extra_filter else "")
        while len(works) < top and cursor:
            if spent + COST_SEARCH_PAGE > budget:
                log("[openalex] budget reached while listing")
                break
            param = "search" if field == "all" else "search.title_and_abstract"
            q = {**({param: search} if search else {}), "sort": "cited_by_count:desc", "filter": filt,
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
                works.append(_record(w))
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


def load_sets(path=SETS_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["sets"]


def fetch_sets(only=None, budget=0.9, out_root=PAPERS_DIR, key=None, sets_file=SETS_FILE,
               log=print):
    """Fetch every set in library_sets.json with ONE shared budget, in file order."""
    sets = load_sets(sets_file)
    if only:
        unknown = set(only) - {s["name"] for s in sets}
        if unknown:
            raise SystemExit(f"Unknown sets: {sorted(unknown)}. Have: {[s['name'] for s in sets]}")
        sets = [s for s in sets if s["name"] in only]
    if key is None:
        key = read_key()
        info = check_key(key)
        log("[openalex] key OK")
        budget = cap_budget(budget, info, log)
    left, results = budget, {}
    for s in sets:
        log(f"\n=== {s['name']}: {s['what']}")
        try:
            r = fetch(s["name"], s.get("search", ""), top=s.get("top", 200),
                      fulltext=s.get("fulltext", 20), budget=left, out_root=out_root, key=key,
                      extra_filter=s.get("filter", ""), types=s.get("types", TYPES),
                      dois=s.get("dois"), log=log)
        except urllib.error.HTTPError as e:
            log(f"[openalex] {s['name']}: HTTP {e.code}, skipped")
            continue
        left -= r["spent"]
        results[s["name"]] = r
    log("\n| set | papers | with abstract | full text | $ |\n|---|---|---|---|---|")
    for n, r in results.items():
        log(f"| {n} | {r['works']} | {r['abstracts']} | {r['fulltexts']} | {r['spent']:.3f} |")
    return results


# ------------------------------------------------------------------ your own PDFs
def pdf_pages(path):
    """Text per page with pdftotext. Scans without a text layer give empty pages."""
    if not shutil.which("pdftotext"):
        raise SystemExit("pdftotext is missing: sudo apt install poppler-utils")
    p = subprocess.run(["pdftotext", "-enc", "UTF-8", path, "-"], capture_output=True)
    if p.returncode:
        raise SystemExit(f"pdftotext failed: {p.stderr.decode('utf-8', 'replace')[:200]}")
    text = p.stdout.decode("utf-8", "replace")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # words split at a line end
    return [" ".join(t.split()) for t in text.split("\f")]


def add_pdf(path, name, title="", year=None, work_id="", out_root=PAPERS_DIR, log=print):
    """Add a PDF you have to a library, page by page. With work_id it becomes the full
    text of a paper already listed there; otherwise it is a new entry."""
    path = os.path.expanduser(path)
    pages = pdf_pages(path)
    secs = [(f"p. {n}", t) for n, t in enumerate(pages, 1) if len(t) > 40]
    if sum(len(t) for _, t in secs) < 1000:
        raise SystemExit("Almost no text in this PDF: it is probably a scan and needs OCR first "
                         "(sudo apt install ocrmypdf; ocrmypdf in.pdf out.pdf).")
    folder = os.path.join(os.path.expanduser(out_root), name)
    os.makedirs(os.path.join(folder, "text"), exist_ok=True)
    wp = os.path.join(folder, "works.jsonl")
    works = [json.loads(l) for l in open(wp, encoding="utf-8") if l.strip()] if os.path.exists(wp) else []
    if work_id:
        if work_id not in {w["id"] for w in works}:
            raise SystemExit(f"{work_id} is not in {wp}; fetch the set first or use --title.")
    else:
        if not title:
            raise SystemExit("Give --title (and --year), or --work-id of a listed paper.")
        work_id = "PDF-" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]
        if work_id not in {w["id"] for w in works}:
            with open(wp, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": work_id, "title": title, "year": year, "cited_by": None,
                                    "doi": None, "abstract": "", "fulltext_available": False},
                                   ensure_ascii=False) + "\n")
    with open(os.path.join(folder, "text", work_id + ".json"), "w", encoding="utf-8") as f:
        json.dump({"id": work_id, "sections": secs}, f, ensure_ascii=False)
    log(f"[openalex] {work_id}: {len(secs)} of {len(pages)} pages with text -> {folder}")
    return work_id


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
            title = f"{w['title']} ({w.get('year')}" + (
                ")" if w.get("cited_by", 0) is None else f", {w.get('cited_by', 0)} citations)")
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
    f.add_argument("--search", default="", help="may be empty if --filter is given")
    f.add_argument("--top", type=int, default=500, help="most cited works to list")
    f.add_argument("--fulltext", type=int, default=80, help="open-access full texts to download")
    f.add_argument("--budget", type=float, default=0.9, help="stop before spending this ($)")
    f.add_argument("--filter", default="", help='extra OpenAlex filter, e.g. "publication_year:>2000"')
    f.add_argument("--out", default=PAPERS_DIR)
    f.add_argument("--field", default="title_abstract", choices=["title_abstract", "all"],
                   help="where the search words must appear (all = also full text: many "
                        "off-topic papers that only mention the topic)")
    g = sub.add_parser("sets", help="fetch the libraries in rag/library_sets.json")
    g.add_argument("--only", default="", help="comma-separated set names")
    g.add_argument("--budget", type=float, default=0.9, help="shared by all sets ($)")
    g.add_argument("--out", default=PAPERS_DIR)
    d = sub.add_parser("add-pdf", help="add a book or paper you have as a PDF")
    d.add_argument("pdf")
    d.add_argument("--name", required=True)
    d.add_argument("--title", default="")
    d.add_argument("--year", type=int)
    d.add_argument("--work-id", default="")
    d.add_argument("--out", default=PAPERS_DIR)
    s = sub.add_parser("search")
    s.add_argument("name")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=4)
    s.add_argument("--out", default=PAPERS_DIR)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.name, a.search, a.top, a.fulltext, a.budget, a.out, extra_filter=a.filter,
              field=a.field)
    elif a.cmd == "sets":
        fetch_sets([x.strip() for x in a.only.split(",") if x.strip()], a.budget, a.out)
    elif a.cmd == "add-pdf":
        add_pdf(a.pdf, a.name, a.title, a.year, a.work_id, a.out)
    else:
        lib = PaperLibrary(os.path.join(os.path.expanduser(a.out), a.name), per_source=a.k)
        print(f"{lib.papers} papers ({lib.fulltexts} full text), {len(lib.chunks)} passages")
        for i, c in enumerate(lib.candidates(a.query)[:a.k], 1):
            print(f"\n[{i}] {c['title']}  {c['path']}\n{c['text'][:700]}")


if __name__ == "__main__":
    main()
