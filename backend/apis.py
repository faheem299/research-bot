"""Every external web API the app connects to, in one file.

This is the only module that makes HTTP requests or knows a URL. Each fetch_*
function makes exactly one request and returns the response as the service
sends it (decoded JSON, or text for arXiv's XML). Turning those responses into
paper dicts happens in papers.py.

    Service           Endpoint                                        Used for
    ----------------  ----------------------------------------------  ------------------
    arXiv             export.arxiv.org/api/query                      search
    Semantic Scholar  api.semanticscholar.org/graph/v1/paper/search   search
    Semantic Scholar  api.semanticscholar.org/graph/v1/author/search  search by author
    OpenAlex          api.openalex.org/works                          search
    Hugging Face      huggingface.co/api/papers/search                search
    Hugging Face      huggingface.co/api/daily_papers                 trending list
    Unpaywall         api.unpaywall.org/v2/{doi}                      free legal PDF copies
    (any)             PDF links found in the results above            download

Every failure is raised as ApiError with a short message the UI can show.
"""
import os
import re
import threading
import time
from urllib.parse import quote

import requests

# =====================================================================
#  Connection settings
# =====================================================================
HEADERS = {"User-Agent": "Ujir/0.1 (personal research tool)"}
TIMEOUT = 25            # seconds, for search / listing calls
PDF_TIMEOUT = 90        # seconds, for PDF downloads

# Optional. Semantic Scholar works without a key but rate-limits hard;
# a free key (set as an environment variable) raises the limit.
SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
# Optional. Without a key OpenAlex shares one small free daily budget per IP address;
# a free key from openalex.org/settings/api gives you your own.
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY", "").strip()
# Unpaywall requires an email address on every request; without one it isn't used.
UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL", "").strip()
RETRIES_ON_429 = 2      # rate-limited requests are retried after a short wait
ARXIV_GAP = 3.0         # seconds between arXiv calls
_arxiv_lock, _arxiv_last = threading.Lock(), 0.0

# =====================================================================
#  Endpoints
# =====================================================================
ARXIV_SEARCH = "https://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
SEMANTIC_SCHOLAR_AUTHORS = "https://api.semanticscholar.org/graph/v1/author/search"
OPENALEX_WORKS = "https://api.openalex.org/works"
HF_PAPERS_SEARCH = "https://huggingface.co/api/papers/search"
HF_DAILY_PAPERS = "https://huggingface.co/api/daily_papers"
UNPAYWALL = "https://api.unpaywall.org/v2"

ARXIV_SITE = "https://arxiv.org"
HF_PAPERS_SITE = "https://huggingface.co/papers"

SEMANTIC_SCHOLAR_FIELDS = "title,authors,year,abstract,openAccessPdf,externalIds,citationCount,url"

# Searchable sources: key used across the app -> name shown in the UI
SOURCES = {
    "arxiv": "arXiv",
    "semantic_scholar": "Semantic Scholar",
    "openalex": "OpenAlex",
    "huggingface": "Hugging Face",
}


class ApiError(Exception):
    """A request failed. The message is short enough to show in the UI."""


# =====================================================================
#  The one place requests are made
# =====================================================================
def _get(url, params=None, headers=None, timeout=TIMEOUT, key_hint=None):
    """GET with retries on 429. key_hint names the env var that would raise the rate limit."""
    for attempt in range(RETRIES_ON_429 + 1):
        try:
            r = requests.get(url, params=params, headers={**HEADERS, **(headers or {})},
                             timeout=timeout, allow_redirects=True)
        except requests.Timeout:
            raise ApiError("timed out")
        except requests.RequestException as e:
            raise ApiError(f"unreachable ({type(e).__name__})")
        if r.status_code != 429 or attempt == RETRIES_ON_429:
            break
        wait = r.headers.get("Retry-After", "")
        time.sleep(min(float(wait), 5) if wait.isdigit() else 1.5 * (attempt + 1))
    if r.status_code == 429:
        raise ApiError("rate-limited, try again in a minute"
                       + (f" (or set {key_hint} for a higher limit)" if key_hint else ""))
    if r.status_code >= 400:
        raise ApiError(f"HTTP {r.status_code}")
    return r


# =====================================================================
#  Search APIs (one function per endpoint)
# =====================================================================
# Each takes a topic, an author name, or both; an empty string means "not given".
def _plain(name):
    """A name as bare words: quotes, commas and | mean something else in these APIs' queries."""
    return " ".join(re.findall(r"\w+", name))


def fetch_arxiv(query, limit, author=""):
    """arXiv search. Returns the Atom XML feed as text. Author only: newest first."""
    # "all:a b c" only applies all: to the first word; require every word instead.
    words = re.findall(r"\w+", query)
    terms = [f"all:{w}" for w in words] + ([f'au:"{_plain(author)}"'] if author else [])
    q = " AND ".join(terms) or f"all:{query}"
    global _arxiv_last
    with _arxiv_lock:                    # arXiv's terms: at most one request every 3 seconds
        time.sleep(max(0.0, _arxiv_last + ARXIV_GAP - time.monotonic()))
        try:
            return _get(ARXIV_SEARCH, {"search_query": q, "start": 0,
                                       "max_results": limit,
                                       "sortBy": "relevance" if query else "submittedDate"}).text
        finally:
            _arxiv_last = time.monotonic()


def fetch_semantic_scholar(query, limit, author=""):
    """Semantic Scholar search. Returns a list of paper objects."""
    headers = {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else None
    key_hint = None if SEMANTIC_SCHOLAR_API_KEY else "SEMANTIC_SCHOLAR_API_KEY"
    if not author:
        r = _get(SEMANTIC_SCHOLAR_SEARCH,
                 {"query": query, "limit": limit, "fields": SEMANTIC_SCHOLAR_FIELDS}, headers,
                 key_hint=key_hint)
        return r.json().get("data") or []

    # Paper search can't filter by author, so take the author's papers and pick from those.
    # shortcut: the 3 best-matching profiles, 500 papers each; page through them if a common name misses papers
    fields = ",".join(f"papers.{f}" for f in SEMANTIC_SCHOLAR_FIELDS.split(","))
    r = _get(SEMANTIC_SCHOLAR_AUTHORS, {"query": _plain(author), "limit": 3, "fields": fields},
             headers, key_hint=key_hint)
    papers = {p["paperId"]: p for a in r.json().get("data") or [] for p in a.get("papers") or []}
    words = set(re.findall(r"\w+", query.lower()))

    def hits(p):
        return len(words & set(re.findall(r"\w+", f"{p.get('title')} {p.get('abstract')}".lower())))

    found = [p for p in papers.values() if not words or hits(p)]
    return sorted(found, key=lambda p: (hits(p), p.get("citationCount") or 0), reverse=True)[:limit]


def fetch_openalex(query, limit, author=""):
    """OpenAlex search. Returns a list of work objects. Author only: most cited first."""
    params = {"per_page": limit}
    if query:
        params["search"] = query
    else:
        params["sort"] = "cited_by_count:desc"
    if author:
        params["filter"] = f"raw_author_name.search:{_plain(author)}"
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    r = _get(OPENALEX_WORKS, params, key_hint=None if OPENALEX_API_KEY else "OPENALEX_API_KEY")
    return r.json().get("results") or []


def fetch_huggingface(query, limit, author=""):
    """Hugging Face paper search (its text search covers author names too). Returns a list of items, each with a "paper" object."""
    return (_get(HF_PAPERS_SEARCH, {"q": f"{query} {author}".strip(), "limit": limit}).json() or [])[:limit]


def fetch_hf_daily(limit=30):
    """Today's trending papers on Hugging Face. Same item shape as fetch_huggingface."""
    return _get(HF_DAILY_PAPERS, {"limit": limit}).json() or []


def fetch_unpaywall(doi):
    """Unpaywall's record for one DOI: where free, legal copies of the paper are."""
    return _get(f"{UNPAYWALL}/{quote(doi, safe='/')}", {"email": UNPAYWALL_EMAIL}).json()


# =====================================================================
#  Downloads
# =====================================================================
def fetch_pdf(url):
    """Download one PDF. Returns its bytes; raises ApiError if the link isn't a PDF."""
    r = _get(url, timeout=PDF_TIMEOUT)
    if r.content[:5] != b"%PDF-":
        raise ApiError("is a web page, not a PDF")
    return r.content


# =====================================================================
#  Links (built here so every URL the app uses is in this file)
# =====================================================================
def arxiv_pdf_url(arxiv_id):
    return f"{ARXIV_SITE}/pdf/{arxiv_id}"


def arxiv_abs_url(arxiv_id):
    return f"{ARXIV_SITE}/abs/{arxiv_id}"


def hf_paper_url(arxiv_id):
    return f"{HF_PAPERS_SITE}/{arxiv_id}"


def is_arxiv_url(url):
    return (url or "").startswith(ARXIV_SITE)
