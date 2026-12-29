"""Looks something up on the internet for the everyday chat. Only when the switch "Check online" is on, and only the search words leave the laptop.

With a key of Tavily (free account, 1,000 searches a month, no card): the whole web. Without one, or when the searches of the month are used up: Wikipedia.
The results are text for the model to read. No page is opened, nothing is run, and the links on the page come from here, not from the model.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

WEB, WIKI = "https://api.tavily.com/search", "https://{language}.wikipedia.org/w/api.php"
MONTH = 950                                                                    # stop before the 1,000 free searches are gone
AGENT = "local-llm-benchmark everyday chat (https://github.com/andrii-patrikei/local-llm-benchmark)"


class NoAnswer(Exception):
    """The search did not work. The text says why."""


def clean(words):
    """The search words without what should not leave the laptop: mail addresses, long numbers (phone, account, card), and at most 150 characters."""
    words = next((x for x in (words or "").splitlines() if x.strip()), "")
    words = re.sub(r"\S+@\S+", " ", words)
    words = re.sub(r"\+?\d(?:[\s().-]{0,2}\d){6,}", lambda m: m.group() if re.fullmatch(r"(1[5-9]|20)\d\d\s?-\s?(1[5-9]|20)\d\d|\d{4}-\d\d-\d\d", m.group()) else " ", words)
    return re.sub(r"\s+", " ", words.strip().strip("\"'`*")).strip()[:150]


def fetch(url, body=None, key=None):
    head = {"User-Agent": AGENT, "Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    with urllib.request.urlopen(urllib.request.Request(url, None if body is None else json.dumps(body).encode(), head), timeout=15) as r:
        return json.loads(r.read(3_000_000))


def tidy(results):
    """At most five results with a title, a normal address and some text."""
    out = []
    for r in results:
        url, text = str(r.get("url") or ""), re.sub(r"\s+", " ", str(r.get("text") or "")).strip()
        if re.match(r"https?://", url) and text:
            out.append({"title": re.sub(r"\s+", " ", str(r.get("title") or url))[:150], "url": url[:500], "text": text[:1400]})
    return out[:5]


class Online:
    def __init__(self, folder, key_file):
        self.count_file, self.key_file, self.lock = os.path.join(folder, "searches.txt"), key_file, threading.Lock()

    def key(self):
        """Read every time, so a new key works without a restart."""
        try:
            with open(self.key_file, encoding="utf-8-sig") as f:
                return f.read().strip().strip("\"'").strip()
        except OSError:
            return ""

    def used(self):
        """Searches of this month. The file has one line: month and number."""
        try:
            with open(self.count_file, encoding="utf-8") as f:
                month, n = f.read().split()
            return int(n) if month == time.strftime("%Y-%m") else 0
        except (OSError, ValueError):
            return 0

    def state(self):
        left = max(0, MONTH - self.used()) if self.key() else None
        return {"by": "the web" if left else "Wikipedia", "left": left}

    def search(self, words):
        """{"by", "words", "results", "note"}. NoAnswer if nothing works."""
        words, note = clean(words), ""
        if not words:
            raise NoAnswer("There was nothing to search for.")
        key = self.key()
        if key and self.used() < MONTH:
            with self.lock:                                                    # counted before, so that a mistake can never cost more than the free searches
                n = self.used() + 1
                with open(self.count_file, "w", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m')} {n}")
            try:
                a = fetch(WEB, {"query": words, "search_depth": "basic", "max_results": 5, "auto_parameters": False}, key)
                found = tidy({**r, "text": r.get("content")} for r in a["results"])
                if found:
                    return {"by": "the web", "words": words, "results": found, "note": ""}
                note = "The web search found nothing, so this is from Wikipedia."
            except urllib.error.HTTPError as e:
                note = {401: "The key of Tavily is wrong", 432: "The free searches of this month are used up", 429: "Too many searches at once"}.get(e.code, f"The web search did not work (error {e.code})") + ", so this is from Wikipedia."
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                note = "The web search did not answer, so this is from Wikipedia."
        elif key:
            note = "The free searches of this month are used up, so this is from Wikipedia."
        language = "uk" if re.search("[іїєґІЇЄҐ]", words) else "ru" if re.search("[а-яА-Я]", words) else "en"
        ask = {"action": "query", "format": "json", "formatversion": "2", "generator": "search", "gsrsearch": words, "gsrlimit": "4", "prop": "extracts|info", "inprop": "url", "exintro": "1", "explaintext": "1", "exlimit": "max"}
        try:
            pages = fetch(WIKI.format(language=language) + "?" + urllib.parse.urlencode(ask)).get("query", {}).get("pages", [])
            found = tidy({"title": p.get("title"), "url": p.get("fullurl"), "text": p.get("extract")} for p in sorted(pages, key=lambda p: p.get("index", 99)))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise NoAnswer("I could not get online, so this answer is not checked.") from None
        if not found:
            raise NoAnswer(f'I found nothing for "{words}", so this answer is not checked.')
        return {"by": "Wikipedia", "words": words, "results": found, "note": note}
