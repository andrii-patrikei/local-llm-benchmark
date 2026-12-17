"""Read articles out of Kiwix ZIM files as plain text.

Uses python-libzim (pip install libzim). No Kiwix app needed.

    from rag.zim_text import iter_articles
    for art in iter_articles("stats.stackexchange.com_en_all.zim",
                             keywords=["self-organizing", "kohonen"], limit=100):
        print(art["title"], len(art["text"]))
"""
import html
import re
from html.parser import HTMLParser

from libzim.reader import Archive

_SKIP_TAGS = {"script", "style", "nav", "header", "footer", "noscript", "svg", "head"}
_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
               "pre", "blockquote", "table", "section", "article"}


class _TextExtractor(HTMLParser):
    """HTML -> text: drops scripts and menus, keeps paragraphs and code."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self.skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self.skip:
            self.skip -= 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(raw):
    p = _TextExtractor()
    p.feed(raw)
    text = html.unescape("".join(p.parts))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def zim_info(path):
    a = Archive(str(path))
    return {"path": str(path), "entries": a.entry_count,
            "articles": a.article_count, "has_fulltext_index": a.has_fulltext_index}


def iter_articles(path, keywords=None, limit=None, min_chars=200,
                  path_prefix=None, keywords_in_title_only=False):
    """Yield dicts {zim, path, title, text} for HTML articles in a ZIM.

    keywords: keep only articles whose title (or text) contains one of them,
              case-insensitive. None keeps everything.
    path_prefix: keep only entries whose path starts with this, e.g. "questions/"
              for Stack Exchange ZIMs.
    """
    a = Archive(str(path))
    kws = [k.lower() for k in keywords] if keywords else None
    found = 0
    get = getattr(a, "get_entry_by_id", None) or a._get_entry_by_id   # newer / older libzim
    for i in range(a.entry_count):
        entry = get(i)
        if entry.is_redirect:
            continue
        if path_prefix and not entry.path.startswith(path_prefix):
            continue
        item = entry.get_item()
        if not item.mimetype.startswith("text/html"):
            continue
        title = entry.title or entry.path
        if kws and keywords_in_title_only and not any(k in title.lower() for k in kws):
            continue
        text = html_to_text(bytes(item.content).decode("utf-8", "replace"))
        if len(text) < min_chars:
            continue
        if kws and not keywords_in_title_only:
            low = (title + "\n" + text).lower()
            if not any(k in low for k in kws):
                continue
        yield {"zim": str(path).replace("\\", "/").split("/")[-1],
               "path": entry.path, "title": title, "text": text}
        found += 1
        if limit and found >= limit:
            return


def chunk_text(text, words=220, overlap=40):
    """Split into overlapping word windows (about 300 tokens each)."""
    w = text.split()
    if len(w) <= words:
        return [" ".join(w)]
    step = words - overlap
    return [" ".join(w[i:i + words]) for i in range(0, len(w) - overlap, step)]
